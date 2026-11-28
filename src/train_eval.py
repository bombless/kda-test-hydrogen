"""Train and evaluate 1-Layer Kimi Linear (KDA) on TinyShakespeare next-token punctuation prediction."""

import argparse
import json
import math
import time
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from kda_model import KimiLinearKDA
from tokenizer import PUNCT_SET, PunctIsolatedBPETokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "tinyshakespeare.txt"
TOKENIZER_PATH = ROOT_DIR / "results" / "tokenizer_512.json"
METRICS_PATH = ROOT_DIR / "results" / "metrics.json"
MODEL_PATH = ROOT_DIR / "results" / "kda_1layer.pt"

TINYSHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)

PUNCT_NAMES = {
    ",": "Comma",
    ".": "Period",
    ":": "Colon",
    ";": "Semicolon",
    "!": "Exclamation",
    "?": "Question",
    "'": "Apostrophe",
    "-": "Hyphen",
    "$": "Dollar",
    "&": "Ampersand",
    '"': "DoubleQuote",
    "(": "LeftParen",
    ")": "RightParen",
}


def ensure_dataset() -> str:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists():
        print(f"[Data] Downloading TinyShakespeare to {DATA_PATH}...")
        urllib.request.urlretrieve(TINYSHAKESPEARE_URL, DATA_PATH)
    return DATA_PATH.read_text(encoding="utf-8")


def build_sequences(token_ids: list[int], punct_ids: set[int], seq_len: int):
    """Create non-overlapping (input_seq, next_is_punct_label, next_token_id) windows."""
    xs, ys, next_toks = [], [], []
    # Step by seq_len so every token in the split is evaluated cleanly without overlap
    total = len(token_ids) - 1
    for start in range(0, total - seq_len + 1, seq_len):
        x_slice = token_ids[start : start + seq_len]
        next_slice = token_ids[start + 1 : start + 1 + seq_len]
        y_slice = [1.0 if tid in punct_ids else 0.0 for tid in next_slice]
        xs.append(x_slice)
        ys.append(y_slice)
        next_toks.append(next_slice)

    return (
        torch.tensor(xs, dtype=torch.long),
        torch.tensor(ys, dtype=torch.float32),
        torch.tensor(next_toks, dtype=torch.long),
    )


def compute_roc_auc(y_true: torch.Tensor, y_score: torch.Tensor) -> float:
    """Compute ROC-AUC using rank statistics without external dependencies."""
    y_true = y_true.bool()
    n_pos = int(y_true.sum().item())
    n_neg = int((~y_true).sum().item())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = torch.argsort(y_score)
    sorted_labels = y_true[order]
    ranks = torch.arange(1, len(y_score) + 1, dtype=torch.float64)
    pos_rank_sum = ranks[sorted_labels].sum().item()
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate Kimi Linear (KDA) variants.")
    parser.add_argument("--layers", type=int, default=1, help="Number of KDA+MLP blocks")
    parser.add_argument("--d-model", type=int, default=64, help="Latent space dimension (d_model)")
    parser.add_argument("--num-heads", type=int, default=4, help="Number of attention heads")
    parser.add_argument("--mlp-hidden", type=int, default=192, help="SwiGLU MLP hidden dimension")
    parser.add_argument("--vocab-size", type=int, default=512, help="BPE vocabulary size")
    parser.add_argument("--epochs", type=int, default=6, help="Training epochs")
    parser.add_argument(
        "--task",
        type=str,
        default="binary",
        choices=["binary", "next_token"],
        help="Training objective: binary (BCE) or next_token (CrossEntropy LM)",
    )
    parser.add_argument("--name", type=str, default="", help="Display name for this architecture")
    parser.add_argument("--tokenizer-out", type=str, default="", help="Output tokenizer JSON path")
    parser.add_argument("--output", type=str, default=str(METRICS_PATH), help="Output metrics JSON path")
    parser.add_argument("--model-out", type=str, default=str(MODEL_PATH), help="Output model checkpoint path")
    parser.add_argument("--threads", type=int, default=0, help="Optional torch.set_num_threads value")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    torch.manual_seed(42)
    t_start = time.time()
    (ROOT_DIR / "results").mkdir(parents=True, exist_ok=True)
    metrics_path = Path(args.output)
    model_path = Path(args.model_out)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load dataset & train/save punctuation-isolated BPE tokenizer
    text = ensure_dataset()
    tokenizer_path = (
        Path(args.tokenizer_out)
        if args.tokenizer_out
        else ROOT_DIR / "results" / f"tokenizer_{args.vocab_size}.json"
    )
    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = PunctIsolatedBPETokenizer(vocab_size=args.vocab_size)
    tokenizer.train(text)
    tokenizer.save(tokenizer_path)

    print(
        f"[Tokenizer] Vocab size = {len(tokenizer.token_to_id)} "
        f"(Punctuation tokens = {len(tokenizer.punct_ids)})"
    )

    token_ids = tokenizer.encode(text)
    split_idx = int(len(token_ids) * 0.85)
    train_ids = token_ids[:split_idx]
    test_ids = token_ids[split_idx:]

    seq_len = 48
    x_train, y_train, next_train = build_sequences(train_ids, tokenizer.punct_ids, seq_len)
    x_test, y_test, next_test = build_sequences(test_ids, tokenizer.punct_ids, seq_len)

    train_loader = DataLoader(
        TensorDataset(x_train, y_train, next_train), batch_size=256, shuffle=True
    )
    test_loader = DataLoader(
        TensorDataset(x_test, y_test, next_test), batch_size=256, shuffle=False
    )

    pos_rate = float(y_train.mean().item())
    print(
        f"[Dataset] Total tokens={len(token_ids):,} | Train seqs={len(x_train):,} | "
        f"Test seqs={len(x_test):,} | Punctuation rate={pos_rate:.2%}"
    )

    # 2. Initialize Kimi Linear (KDA) model
    num_layers = args.layers
    d_model = args.d_model
    num_heads = args.num_heads
    mlp_hidden = args.mlp_hidden
    vocab_size = len(tokenizer.token_to_id)
    output_dim = vocab_size if args.task == "next_token" else 1
    punct_id_list = sorted(tokenizer.punct_ids)
    punct_id_tensor = torch.tensor(punct_id_list, dtype=torch.long)

    default_suffix = " Next-Token LM" if args.task == "next_token" else ""
    arch_name = args.name or f"Kimi Linear ({num_layers}-Layer KDA, d={d_model}{default_suffix})"
    model = KimiLinearKDA(
        vocab_size=vocab_size,
        num_layers=num_layers,
        d_model=d_model,
        num_heads=num_heads,
        mlp_hidden=mlp_hidden,
        conv_kernel=4,
        output_dim=output_dim,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[Model] {arch_name} | layers={num_layers}, d_model={d_model}, heads={num_heads}, "
        f"head_dim={d_model // num_heads}, mlp_hidden={mlp_hidden} | Params={n_params:,}"
    )

    # 3. Train
    epochs = args.epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs * len(train_loader)
    )

    train_history = []
    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        ep_correct = 0
        ep_lm_correct = 0
        ep_total = 0
        t_ep = time.time()

        for bx, by, bnext in train_loader:
            optimizer.zero_grad()
            logits = model(bx)
            if args.task == "next_token":
                loss = F.cross_entropy(logits.reshape(-1, vocab_size), bnext.reshape(-1))
            else:
                loss = F.binary_cross_entropy_with_logits(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            ep_loss += loss.item() * by.numel()
            if args.task == "next_token":
                with torch.no_grad():
                    probs = F.softmax(logits, dim=-1)
                    p_punct = probs.index_select(-1, punct_id_tensor).sum(dim=-1)
                    preds = (p_punct >= 0.5).float()
                    ep_lm_correct += int((logits.argmax(dim=-1) == bnext).sum().item())
            else:
                preds = (logits > 0.0).float()
            ep_correct += int((preds == by).sum().item())
            ep_total += by.numel()

        avg_loss = ep_loss / ep_total
        acc = ep_correct / ep_total
        elapsed = time.time() - t_ep
        hist_entry = {"epoch": epoch, "loss": round(avg_loss, 4), "accuracy": round(acc, 4)}
        if args.task == "next_token":
            lm_acc = ep_lm_correct / ep_total
            hist_entry["lm_accuracy"] = round(lm_acc, 4)
            print(
                f"  Epoch {epoch}/{epochs} | CE Loss: {avg_loss:.4f} | "
                f"LM Acc: {lm_acc:.2%} | Punct Acc: {acc:.2%} | Time: {elapsed:.1f}s"
            )
        else:
            print(
                f"  Epoch {epoch}/{epochs} | Loss: {avg_loss:.4f} | "
                f"Train Acc: {acc:.2%} | Time: {elapsed:.1f}s"
            )
        train_history.append(hist_entry)

    torch.save(model.state_dict(), model_path)

    # 4. Evaluate on test set & compute per-punctuation performance
    model.eval()
    all_logits, all_labels, all_next_toks = [], [], []
    with torch.no_grad():
        for bx, by, bnext in test_loader:
            logits = model(bx)
            if args.task == "next_token":
                all_logits.append(logits.reshape(-1, vocab_size))
            else:
                all_logits.append(logits.reshape(-1))
            all_labels.append(by.reshape(-1))
            all_next_toks.append(bnext.reshape(-1))

    logits_flat = torch.cat(all_logits)
    labels_flat = torch.cat(all_labels)
    next_toks_flat = torch.cat(all_next_toks)

    extra_eval = {}
    if args.task == "next_token":
        test_ce_loss = float(F.cross_entropy(logits_flat, next_toks_flat).item())
        lm_acc = float((logits_flat.argmax(dim=-1) == next_toks_flat).float().mean().item())
        probs_vocab = F.softmax(logits_flat, dim=-1)
        probs_flat = probs_vocab.index_select(-1, punct_id_tensor).sum(dim=-1)
        preds_flat = (probs_flat >= 0.5).float()
        test_loss = float(
            F.binary_cross_entropy(probs_flat.clamp(1e-7, 1.0 - 1e-7), labels_flat).item()
        )
        extra_eval = {
            "test_ce_loss": round(test_ce_loss, 4),
            "test_perplexity": round(math.exp(test_ce_loss), 4),
            "test_lm_accuracy": round(lm_acc, 4),
        }
    else:
        probs_flat = torch.sigmoid(logits_flat)
        preds_flat = (probs_flat >= 0.5).float()
        test_loss = float(F.binary_cross_entropy_with_logits(logits_flat, labels_flat).item())
    tp = int(((preds_flat == 1) & (labels_flat == 1)).sum().item())
    fp = int(((preds_flat == 1) & (labels_flat == 0)).sum().item())
    tn = int(((preds_flat == 0) & (labels_flat == 0)).sum().item())
    fn = int(((preds_flat == 0) & (labels_flat == 1)).sum().item())

    accuracy = (tp + tn) / max(1, tp + fp + tn + fn)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    roc_auc = compute_roc_auc(labels_flat, probs_flat)

    # Per-punctuation breakdown
    per_punct = []
    for tid in sorted(tokenizer.punct_ids):
        sym = tokenizer.id_to_token[tid]
        mask = next_toks_flat == tid
        count = int(mask.sum().item())
        if count == 0:
            per_punct.append(
                {
                    "symbol": sym,
                    "name": PUNCT_NAMES.get(sym, f"U+{ord(sym):04X}"),
                    "token_id": tid,
                    "count": 0,
                    "tp": 0,
                    "fn": 0,
                    "recall": None,
                    "mean_prob": None,
                    "median_prob": None,
                }
            )
            continue

        p_probs = probs_flat[mask]
        p_preds = preds_flat[mask]
        p_tp = int((p_preds == 1).sum().item())
        p_fn = count - p_tp
        per_punct.append(
            {
                "symbol": sym,
                "name": PUNCT_NAMES.get(sym, f"U+{ord(sym):04X}"),
                "token_id": tid,
                "count": count,
                "tp": p_tp,
                "fn": p_fn,
                "recall": round(p_tp / count, 4),
                "mean_prob": round(float(p_probs.mean().item()), 4),
                "median_prob": round(float(p_probs.median().item()), 4),
            }
        )

    # Sort by test count descending so most common punctuation marks appear first
    per_punct.sort(key=lambda r: r["count"], reverse=True)

    total_time = round(time.time() - t_start, 2)
    results = {
        "architecture": {
            "name": arch_name,
            "layers": num_layers,
            "vocab_size": len(tokenizer.token_to_id),
            "d_model": d_model,
            "num_heads": num_heads,
            "head_dim": d_model // num_heads,
            "mlp_hidden": mlp_hidden,
            "seq_len": seq_len,
            "params": n_params,
        },
        "dataset": {
            "name": "TinyShakespeare",
            "total_tokens": len(token_ids),
            "train_tokens": len(train_ids),
            "test_tokens": len(test_ids),
            "test_samples": int(labels_flat.numel()),
            "test_punct_rate": round(float(labels_flat.mean().item()), 4),
        },
        "overall": {
            "task": args.task,
            "test_loss": round(test_loss, 4),
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "roc_auc": round(roc_auc, 4),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "train_time_sec": total_time,
            **extra_eval,
        },
        "train_history": train_history,
        "per_punctuation": per_punct,
    }

    metrics_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # Print clear summary table to console
    print("\n" + "=" * 72)
    print(f"  {arch_name} — Test Results (TinyShakespeare)")
    print("=" * 72)
    print(
        f"  Accuracy : {accuracy:.2%} | Precision: {precision:.2%} | "
        f"Recall: {recall:.2%} | F1: {f1:.2%} | AUC: {roc_auc:.4f}"
    )
    print("-" * 72)
    print(f"  {'Sym':<5} {'Name':<13} {'Count':>7} {'TP':>6} {'FN':>6} {'Recall':>9} {'MeanProb':>10}")
    print("-" * 72)
    for row in per_punct:
        rec_str = f"{row['recall']:.2%}" if row["recall"] is not None else "N/A"
        prob_str = f"{row['mean_prob']:.2%}" if row["mean_prob"] is not None else "N/A"
        print(
            f"  {row['symbol']:<5} {row['name']:<13} {row['count']:>7} "
            f"{row['tp']:>6} {row['fn']:>6} {rec_str:>9} {prob_str:>10}"
        )
    print("=" * 72 + "\n")


if __name__ == "__main__":
    main()
