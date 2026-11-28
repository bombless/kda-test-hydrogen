"""Download/load Project Gutenberg texts, strip OOV chars/words, and score Perplexity with KDA NTP."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import re
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F

from kda_model import KimiLinearKDA
from tokenizer import PunctIsolatedBPETokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_TOKENIZER = ROOT_DIR / "results" / "tokenizer_512.json"
DEFAULT_CKPT = ROOT_DIR / "results" / "kda_1layer_ntp.pt"
DEFAULT_SHAKESPEARE = ROOT_DIR / "data" / "tinyshakespeare.txt"
DEFAULT_CACHE_DIR = ROOT_DIR / "data" / "gutenberg_raw"
DEFAULT_REPORT = ROOT_DIR / "results" / "gutenberg_ppl_report.json"

# Curated sample of classic English drama, poetry, and 16th-19th century literature.
# Note: Complete Works of Shakespeare (e.g. pg100) is intentionally excluded to avoid test-set leakage.
DEFAULT_GUTENBERG_IDS = [
    779,    # Christopher Marlowe - The Tragical History of Doctor Faustus
    1094,   # Christopher Marlowe - Tamburlaine the Great, Part 1
    1589,   # Christopher Marlowe - The Jew of Malta
    4018,   # Ben Jonson - Volpone
    4081,   # Ben Jonson - The Alchemist
    2232,   # John Webster - The Duchess of Malfi
    19022,  # Thomas Middleton & William Rowley - The Changeling
    26,     # John Milton - Paradise Lost
    58,     # John Milton - Paradise Regained
    20,     # John Milton - Paradise Lost (alt) / Poetry -> actually 20 is Paradise Lost, 1745 is Samson Agonistes
    1745,   # John Milton - Samson Agonistes
    844,    # Oscar Wilde - The Importance of Being Earnest
    790,    # Oscar Wilde - Lady Windermere's Fan
    1928,   # Richard Brinsley Sheridan - The School for Scandal
    24761,  # Richard Brinsley Sheridan - The Rivals
    1342,   # Jane Austen - Pride and Prejudice
    158,    # Jane Austen - Emma
    98,     # Charles Dickens - A Tale of Two Cities
    1400,   # Charles Dickens - Great Expectations
    2701,   # Herman Melville - Moby-Dick
]

START_RE = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.IGNORECASE)
END_RE = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.IGNORECASE)
TITLE_RE = re.compile(r"^Title:\s*(.+)$", re.MULTILINE | re.IGNORECASE)


def extract_title(raw_text: str, fallback: str) -> str:
    m = TITLE_RE.search(raw_text[:4000])
    if m:
        return m.group(1).strip()[:60]
    return fallback


def strip_gutenberg_boilerplate(raw_text: str) -> str:
    start_m = START_RE.search(raw_text)
    if start_m:
        raw_text = raw_text[start_m.end() :]
    end_m = END_RE.search(raw_text)
    if end_m:
        raw_text = raw_text[: end_m.start()]
    return raw_text.strip()


def clean_to_vocab(text: str, allowed_chars: set[str]) -> tuple[str, float]:
    """Normalize common typography and drop words/symbols outside allowed_chars."""
    if not text:
        return "", 1.0

    # Normalize common curly quotes and dashes before checking OOV
    text = (
        text.replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2014", "-")
        .replace("\u2013", "-")
    )

    total_chars = len(text)
    oov_chars = sum(1 for ch in text if ch not in allowed_chars)
    oov_ratio = oov_chars / max(1, total_chars)

    # Drop any whitespace-separated token that contains OOV letters/digits (e.g., numbers, foreign words),
    # while stripping isolated OOV punctuation (e.g., quotes/brackets) around otherwise valid words.
    cleaned_lines: list[str] = []
    for line in text.split("\n"):
        if not line.strip():
            cleaned_lines.append("")
            continue
        kept_words: list[str] = []
        for word in line.split():
            # Strip leading/trailing OOV punctuation such as ", (, ), [, ], *, _
            stripped = "".join(ch for ch in word if ch in allowed_chars or ch.isalnum())
            # If any remaining char is outside allowed_chars (e.g. digits or accented letters), drop word
            if stripped and all(ch in allowed_chars for ch in stripped):
                kept_words.append(stripped)
        if kept_words:
            cleaned_lines.append(" ".join(kept_words))

    cleaned = "\n".join(cleaned_lines)
    # Collapse 3+ consecutive newlines into 2
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned, oov_ratio


def build_shakespeare_shingles(path: Path, shingle_len: int = 80) -> set[str]:
    if not path.exists():
        return set()
    text = path.read_text(encoding="utf-8")
    # Focus on the test split (last 15%) + full text sampling for fast overlap detection
    split_pos = int(len(text) * 0.85)
    test_text = " ".join(text[split_pos:].split())
    shingles = set()
    step = 40
    for i in range(0, max(0, len(test_text) - shingle_len + 1), step):
        shingles.add(test_text[i : i + shingle_len])
    return shingles


def check_leakage(cleaned_text: str, test_shingles: set[str], shingle_len: int = 80) -> float:
    if not test_shingles or len(cleaned_text) < shingle_len:
        return 0.0
    norm = " ".join(cleaned_text.split())
    hits = 0
    checks = 0
    step = 200
    for i in range(0, len(norm) - shingle_len + 1, step):
        checks += 1
        if norm[i : i + shingle_len] in test_shingles:
            hits += 1
    return hits / max(1, checks)


def _gutenberg_mirror_path(book_id: int) -> str:
    s = str(book_id)
    prefix = "/".join(s[:-1]) if len(s) > 1 else "0"
    return f"{prefix}/{book_id}"


def download_gutenberg(book_id: int, cache_dir: Path) -> Path | None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"pg{book_id}.txt"
    if out_path.exists() and out_path.stat().st_size > 1000:
        return out_path

    mirror_sub = _gutenberg_mirror_path(book_id)
    urls = [
        f"https://mirrors.xmission.com/gutenberg/{mirror_sub}/{book_id}-0.txt",
        f"https://mirrors.xmission.com/gutenberg/{mirror_sub}/{book_id}.txt",
        f"https://mirror.csclub.uwaterloo.ca/gutenberg/{mirror_sub}/{book_id}-0.txt",
        f"https://mirror.csclub.uwaterloo.ca/gutenberg/{mirror_sub}/{book_id}.txt",
        f"https://gutenberg.pglaf.org/cache/epub/{book_id}/pg{book_id}.txt",
        f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt",
        f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt",
        f"https://www.gutenberg.org/files/{book_id}/{book_id}.txt",
    ]
    ssl_ctx = None
    try:
        import certifi
        ssl_ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        pass

    headers = {"User-Agent": "kda-test-h-corpus-filter/1.0"}
    for url in urls:
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=8, context=ssl_ctx) as resp:
                data = resp.read()
                if len(data) > 1000:
                    out_path.write_bytes(data)
                    return out_path
        except (urllib.error.URLError, TimeoutError, OSError):
            continue
    return None


@torch.no_grad()
def score_perplexity(
    model: KimiLinearKDA,
    token_ids: list[int],
    punct_ids: set[int],
    seq_len: int = 48,
    batch_size: int = 256,
    max_tokens: int = 200_000,
) -> dict[str, float]:
    if max_tokens > 0 and len(token_ids) > max_tokens:
        eval_ids = token_ids[:max_tokens]
    else:
        eval_ids = token_ids

    xs, ys = [], []
    total = len(eval_ids) - 1
    for start in range(0, total - seq_len + 1, seq_len):
        xs.append(eval_ids[start : start + seq_len])
        ys.append(eval_ids[start + 1 : start + 1 + seq_len])

    if not xs:
        return {"ce_loss": float("inf"), "perplexity": float("inf"), "lm_acc": 0.0, "punct_rate": 0.0, "eval_tokens": 0}

    x_tensor = torch.tensor(xs, dtype=torch.long)
    y_tensor = torch.tensor(ys, dtype=torch.long)

    total_nll = 0.0
    total_correct = 0
    total_tokens = y_tensor.numel()
    vocab_size = model.vocab_size

    for i in range(0, len(x_tensor), batch_size):
        bx = x_tensor[i : i + batch_size]
        by = y_tensor[i : i + batch_size]
        logits = model(bx)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), by.reshape(-1), reduction="sum")
        total_nll += float(loss.item())
        total_correct += int((logits.argmax(dim=-1) == by).sum().item())

    avg_ce = total_nll / total_tokens
    ppl = math.exp(min(avg_ce, 20.0))
    lm_acc = total_correct / total_tokens
    punct_rate = sum(1 for tid in eval_ids if tid in punct_ids) / max(1, len(eval_ids))

    return {
        "ce_loss": round(avg_ce, 4),
        "perplexity": round(ppl, 2),
        "lm_acc": round(lm_acc, 4),
        "punct_rate": round(punct_rate, 4),
        "eval_tokens": total_tokens,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filter Project Gutenberg texts using KDA NTP Perplexity.")
    parser.add_argument("--ids", type=int, nargs="*", default=None, help="Gutenberg book IDs to fetch & score")
    parser.add_argument("--ids-file", type=str, default="", help="Optional file containing Gutenberg book IDs (one per line)")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent download workers")
    parser.add_argument("--local-dir", type=str, default="", help="Optional directory of local .txt files to score")
    parser.add_argument("--cache-dir", type=str, default=str(DEFAULT_CACHE_DIR), help="Download cache directory")
    parser.add_argument("--tokenizer", type=str, default=str(DEFAULT_TOKENIZER), help="Tokenizer JSON path")
    parser.add_argument("--ckpt", type=str, default=str(DEFAULT_CKPT), help="Trained NTP model checkpoint")
    parser.add_argument("--max-tokens", type=int, default=200_000, help="Max tokens per book to score (0 = full book)")
    parser.add_argument("--threads", type=int, default=0, help="Optional torch.set_num_threads")
    parser.add_argument("--report", type=str, default=str(DEFAULT_REPORT), help="Output JSON report path")
    parser.add_argument("--save-corpus", type=str, default="", help="Optional path to save filtered corpus")
    parser.add_argument("--target-mb", type=float, default=100.0, help="Target corpus size in MB when --save-corpus is set")
    parser.add_argument("--min-ppl", type=float, default=20.0, help="Min PPL threshold for corpus export")
    parser.add_argument("--max-ppl", type=float, default=100.0, help="Max PPL threshold for corpus export")
    parser.add_argument("--min-punct", type=float, default=0.06, help="Min punctuation rate for corpus export")
    parser.add_argument("--max-punct", type=float, default=0.18, help="Max punctuation rate for corpus export")
    parser.add_argument("--max-oov", type=float, default=0.05, help="Max OOV char ratio for corpus export")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    tokenizer = PunctIsolatedBPETokenizer.load(args.tokenizer)
    allowed_chars = {tok for tok in tokenizer.token_to_id if len(tok) == 1}
    print(f"[Tokenizer] Loaded vocab={len(tokenizer.token_to_id)}, base_chars={len(allowed_chars)}")

    model = KimiLinearKDA(
        vocab_size=len(tokenizer.token_to_id),
        num_layers=1,
        d_model=64,
        num_heads=4,
        mlp_hidden=192,
        conv_kernel=4,
        output_dim=len(tokenizer.token_to_id),
    )
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    model.eval()
    print(f"[Model] Loaded NTP checkpoint from {args.ckpt}")

    test_shingles = build_shakespeare_shingles(DEFAULT_SHAKESPEARE)

    # Collect sources: either local directory or Gutenberg IDs
    sources: list[tuple[str, str, Path]] = []
    if args.local_dir:
        for p in sorted(Path(args.local_dir).glob("*.txt")):
            sources.append((p.stem, p.name, p))
    else:
        if args.ids_file:
            raw_ids = Path(args.ids_file).read_text(encoding="utf-8").split()
            book_ids = [int(x) for x in raw_ids if x.strip().isdigit()]
        elif args.ids is not None:
            book_ids = args.ids
        else:
            book_ids = DEFAULT_GUTENBERG_IDS
        cache_dir = Path(args.cache_dir)
        results_map: dict[int, Path | None] = {}
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            fut_to_bid = {pool.submit(download_gutenberg, bid, cache_dir): bid for bid in book_ids}
            for fut in as_completed(fut_to_bid):
                bid = fut_to_bid[fut]
                try:
                    results_map[bid] = fut.result()
                except Exception:
                    results_map[bid] = None
        for bid in book_ids:
            path = results_map.get(bid)
            if path is None:
                print(f"[Download] Gutenberg ID {bid}... FAILED")
                continue
            sources.append((f"pg{bid}", f"pg{bid}.txt", path))
        print(f"[Download] Ready: {len(sources)}/{len(book_ids)} books cached in {cache_dir}")

    records = []
    cleaned_texts: dict[str, str] = {}
    t0 = time.time()

    for key, fallback_name, path in sources:
        raw_text = path.read_text(encoding="utf-8", errors="ignore")
        title = extract_title(raw_text, fallback_name)
        body = strip_gutenberg_boilerplate(raw_text)
        cleaned, oov_ratio = clean_to_vocab(body, allowed_chars)
        if len(cleaned) < 2000:
            print(f"  [Skip] {key} ({title}): too short after cleaning ({len(cleaned)} chars)")
            continue

        leak_ratio = check_leakage(cleaned, test_shingles)
        token_ids = tokenizer.encode(cleaned)
        metrics = score_perplexity(
            model,
            token_ids,
            tokenizer.punct_ids,
            seq_len=48,
            batch_size=256,
            max_tokens=args.max_tokens,
        )
        clean_mb = len(cleaned.encode("utf-8")) / (1024 * 1024)
        rec = {
            "id": key,
            "title": title,
            "clean_mb": round(clean_mb, 3),
            "total_tokens": len(token_ids),
            "oov_char_ratio": round(oov_ratio, 4),
            "test_leak_ratio": round(leak_ratio, 4),
            **metrics,
        }
        records.append(rec)
        cleaned_texts[key] = cleaned
        print(
            f"  [Scored] {key:<8} | PPL={rec['perplexity']:>6.2f} | "
            f"Punct={rec['punct_rate']:.2%} | OOV={rec['oov_char_ratio']:.2%} | "
            f"Size={rec['clean_mb']:.2f}MB | {title}"
        )

    records.sort(key=lambda r: r["perplexity"])

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 92)
    print(f"  Gutenberg Domain Filtering Report (sorted by PPL, elapsed={time.time() - t0:.1f}s)")
    print("=" * 92)
    print(f"  {'ID':<8} {'PPL':>7} {'LM_Acc':>7} {'Punct%':>7} {'OOV%':>7} {'Leak%':>7} {'MB':>6}  Title")
    print("-" * 92)
    for r in records:
        print(
            f"  {r['id']:<8} {r['perplexity']:>7.2f} {r['lm_acc']:>7.2%} {r['punct_rate']:>7.2%} "
            f"{r['oov_char_ratio']:>7.2%} {r['test_leak_ratio']:>7.2%} {r['clean_mb']:>6.2f}  {r['title']}"
        )
    print("=" * 92)
    print(f"Report saved to {report_path}")

    if args.save_corpus:
        out_corpus = Path(args.save_corpus)
        out_corpus.parent.mkdir(parents=True, exist_ok=True)
        selected_chunks = []
        acc_bytes = 0
        target_bytes = int(args.target_mb * 1024 * 1024)
        for r in records:
            if r["test_leak_ratio"] > 0.0:
                continue
            if r["oov_char_ratio"] > args.max_oov:
                continue
            if not (args.min_ppl <= r["perplexity"] <= args.max_ppl):
                continue
            if not (args.min_punct <= r["punct_rate"] <= args.max_punct):
                continue
            txt = cleaned_texts[r["id"]]
            selected_chunks.append(txt)
            acc_bytes += len(txt.encode("utf-8"))
            if acc_bytes >= target_bytes:
                break
        out_corpus.write_text("\n\n".join(selected_chunks), encoding="utf-8")
        print(f"Saved filtered corpus ({acc_bytes / (1024 * 1024):.2f} MB, {len(selected_chunks)} books) to {out_corpus}")


if __name__ == "__main__":
    main()
