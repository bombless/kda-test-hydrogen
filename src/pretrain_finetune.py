"""Pretrain 1-Layer KDA (Next-Token LM) on filtered Gutenberg corpus, then fine-tune on TinyShakespeare with val threshold tuning."""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from kda_model import KimiLinearKDA
from tokenizer import PunctIsolatedBPETokenizer
from train_eval import PUNCT_NAMES, build_sequences, compute_roc_auc

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS = ROOT_DIR / "data" / "pretrain_corpus.txt"
DEFAULT_TOKEN_CACHE = ROOT_DIR / "data" / "pretrain_tokens.pt"
DEFAULT_SHAKESPEARE = ROOT_DIR / "data" / "tinyshakespeare.txt"
DEFAULT_TOKENIZER = ROOT_DIR / "results" / "tokenizer_512.json"
DEFAULT_PRETRAIN_CKPT = ROOT_DIR / "results" / "kda_1layer_pretrained_ntp.pt"
DEFAULT_FT_CKPT = ROOT_DIR / "results" / "kda_1layer_pretrained_ft.pt"
DEFAULT_METRICS_OUT = ROOT_DIR / "results" / "metrics_pretrained_ft.json"
BASELINE_METRICS = ROOT_DIR / "results" / "metrics.json"


def encode_corpus_cached(
    corpus_path: Path, tokenizer: PunctIsolatedBPETokenizer, cache_path: Path
) -> torch.Tensor:
    """Encode corpus text to 1D int64 tensor, caching to disk for fast reuse."""
    if cache_path.exists() and cache_path.stat().st_mtime >= corpus_path.stat().st_mtime:
        print(f"[Data] Loading cached corpus tokens from {cache_path}...")
        return torch.load(cache_path, map_location="cpu")

    print(f"[Data] Encoding {corpus_path} ({corpus_path.stat().st_size / (1024*1024):.2f} MB)...")
    t0 = time.time()
    text = corpus_path.read_text(encoding="utf-8")
    # Encode in ~500 KB chunks on newline boundaries to keep memory low and show progress
    chunk_size = 500_000
    all_ids: list[int] = []
    pos = 0
    n = len(text)
    while pos < n:
        end = min(n, pos + chunk_size)
        if end < n:
            nl = text.find("\n", end)
            if nl != -1 and nl - end < 5000:
                end = nl + 1
        all_ids.extend(tokenizer.encode(text[pos:end]))
        pos = end
        print(f"  Encoded {pos / n:.1%} ({len(all_ids):,} tokens)...", flush=True)

    tensor_ids = torch.tensor(all_ids, dtype=torch.long)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensor_ids, cache_path)
    print(f"[Data] Encoded {len(tensor_ids):,} tokens in {time.time() - t0:.1f}s -> {cache_path}")
    return tensor_ids


def pretrain_ntp(
    token_ids: torch.Tensor,
    vocab_size: int,
    seq_len: int = 48,
    batch_size: int = 1024,
    epochs: int = 1,
    max_steps: int = 0,
    lr: float = 4e-3,
    ckpt_path: Path = DEFAULT_PRETRAIN_CKPT,
) -> tuple[KimiLinearKDA, dict]:
    """Next-Token Prediction pretraining on the filtered Gutenberg corpus."""
    n_seqs = (len(token_ids) - 1) // seq_len
    trimmed = token_ids[: n_seqs * seq_len + 1]
    xs = trimmed[:-1].view(n_seqs, seq_len)
    ys = trimmed[1:].view(n_seqs, seq_len)

    loader = DataLoader(TensorDataset(xs, ys), batch_size=batch_size, shuffle=True, drop_last=False)
    total_steps = epochs * len(loader)
    if max_steps > 0:
        total_steps = min(total_steps, max_steps)

    model = KimiLinearKDA(
        vocab_size=vocab_size,
        num_layers=1,
        d_model=64,
        num_heads=4,
        mlp_hidden=192,
        conv_kernel=4,
        output_dim=vocab_size,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps))

    print(
        f"[Pretrain] Sequences={n_seqs:,} ({n_seqs * seq_len:,} tokens) | "
        f"batch_size={batch_size} | steps={total_steps:,}"
    )

    model.train()
    t0 = time.time()
    step = 0
    running_loss = 0.0
    running_correct = 0
    running_toks = 0
    last_log_t = t0
    history = []

    for ep in range(1, epochs + 1):
        for bx, by in loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = F.cross_entropy(logits.reshape(-1, vocab_size), by.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            step += 1
            ntoks = by.numel()
            running_loss += float(loss.item()) * ntoks
            with torch.no_grad():
                running_correct += int((logits.argmax(dim=-1) == by).sum().item())
            running_toks += ntoks

            if step % 100 == 0 or step == total_steps:
                avg_ce = running_loss / max(1, running_toks)
                ppl = math.exp(min(avg_ce, 20.0))
                lm_acc = running_correct / max(1, running_toks)
                elapsed = time.time() - t0
                tok_s = running_toks / max(1e-6, time.time() - last_log_t)
                print(
                    f"  [Step {step:>5}/{total_steps}] CE={avg_ce:.4f} | PPL={ppl:.2f} | "
                    f"LM_Acc={lm_acc:.2%} | {tok_s:,.0f} tok/s | Elapsed={elapsed:.1f}s",
                    flush=True,
                )
                history.append(
                    {
                        "step": step,
                        "epoch": ep,
                        "ce_loss": round(avg_ce, 4),
                        "perplexity": round(ppl, 2),
                        "lm_accuracy": round(lm_acc, 4),
                    }
                )
                running_loss = 0.0
                running_correct = 0
                running_toks = 0
                last_log_t = time.time()

            if max_steps > 0 and step >= max_steps:
                break
        if max_steps > 0 and step >= max_steps:
            break

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_path)
    total_time = round(time.time() - t0, 2)
    print(f"[Pretrain] Saved checkpoint to {ckpt_path} in {total_time:.1f}s")
    return model, {
        "pretrain_tokens": int(n_seqs * seq_len),
        "steps_completed": step,
        "batch_size": batch_size,
        "train_time_sec": total_time,
        "history": history,
    }


def eval_binary_metrics(
    probs_flat: torch.Tensor,
    labels_flat: torch.Tensor,
    next_toks_flat: torch.Tensor,
    tokenizer: PunctIsolatedBPETokenizer,
    threshold: float,
) -> dict:
    preds_flat = (probs_flat >= threshold).float()
    test_loss = float(
        F.binary_cross_entropy(probs_flat.clamp(1e-7, 1.0 - 1e-7), labels_flat).item()
    )
    tp = int(((preds_flat == 1) & (labels_flat == 1)).sum().item())
    fp = int(((preds_flat == 1) & (labels_flat == 0)).sum().item())
    tn = int(((preds_flat == 0) & (labels_flat == 0)).sum().item())
    fn = int(((preds_flat == 0) & (labels_flat == 1)).sum().item())

    accuracy = (tp + tn) / max(1, tp + fp + tn + fn)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    roc_auc = compute_roc_auc(labels_flat, probs_flat)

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
        per_punct.append(
            {
                "symbol": sym,
                "name": PUNCT_NAMES.get(sym, f"U+{ord(sym):04X}"),
                "token_id": tid,
                "count": count,
                "tp": p_tp,
                "fn": count - p_tp,
                "recall": round(p_tp / count, 4),
                "mean_prob": round(float(p_probs.mean().item()), 4),
                "median_prob": round(float(p_probs.median().item()), 4),
            }
        )
    per_punct.sort(key=lambda r: r["count"], reverse=True)

    return {
        "threshold": round(threshold, 3),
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
        "per_punctuation": per_punct,
    }


def collect_punct_probs(
    model: KimiLinearKDA,
    loader: DataLoader,
    mode: str,
    punct_id_tensor: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    model.eval()
    all_probs, all_labels, all_next = [], [], []
    with torch.no_grad():
        for bx, by, bnext in loader:
            logits = model(bx)
            if mode == "next_token":
                probs = F.softmax(logits, dim=-1).index_select(-1, punct_id_tensor).sum(dim=-1)
            else:
                probs = torch.sigmoid(logits)
            all_probs.append(probs.reshape(-1))
            all_labels.append(by.reshape(-1))
            all_next.append(bnext.reshape(-1))
    return torch.cat(all_probs), torch.cat(all_labels), torch.cat(all_next)


def tune_threshold(val_probs: torch.Tensor, val_labels: torch.Tensor) -> tuple[float, float]:
    """Sweep probability threshold on validation set to maximize F1."""
    best_t = 0.5
    best_f1 = -1.0
    for step in range(5, 96):
        t = step / 100.0
        preds = (val_probs >= t).float()
        tp = float(((preds == 1) & (val_labels == 1)).sum().item())
        fp = float(((preds == 1) & (val_labels == 0)).sum().item())
        fn = float(((preds == 0) & (val_labels == 1)).sum().item())
        prec = tp / max(1.0, tp + fp)
        rec = tp / max(1.0, tp + fn)
        f1 = 2 * prec * rec / max(1e-12, prec + rec)
        if f1 > best_f1:
            best_f1 = f1
            best_t = t
    return best_t, best_f1


def finetune_shakespeare(
    pretrained_ntp: KimiLinearKDA,
    tokenizer: PunctIsolatedBPETokenizer,
    shakespeare_path: Path,
    mode: str = "binary",
    epochs: int = 6,
    lr: float = 3e-3,
    seq_len: int = 48,
) -> tuple[KimiLinearKDA, dict]:
    """Fine-tune pretrained KDA on TinyShakespeare (75% train / 10% val / 15% test) with val threshold tuning."""
    text = shakespeare_path.read_text(encoding="utf-8")
    token_ids = tokenizer.encode(text)

    # Keep exact same 15% test split as train_eval.py; split first 85% into 75% train + 10% val
    train_end = int(len(token_ids) * 0.75)
    val_end = int(len(token_ids) * 0.85)
    ft_train_ids = token_ids[:train_end]
    val_ids = token_ids[train_end:val_end]
    test_ids = token_ids[val_end:]

    x_train, y_train, next_train = build_sequences(ft_train_ids, tokenizer.punct_ids, seq_len)
    x_val, y_val, next_val = build_sequences(val_ids, tokenizer.punct_ids, seq_len)
    x_test, y_test, next_test = build_sequences(test_ids, tokenizer.punct_ids, seq_len)

    train_loader = DataLoader(TensorDataset(x_train, y_train, next_train), batch_size=256, shuffle=True)
    val_loader = DataLoader(TensorDataset(x_val, y_val, next_val), batch_size=256, shuffle=False)
    test_loader = DataLoader(TensorDataset(x_test, y_test, next_test), batch_size=256, shuffle=False)

    vocab_size = len(tokenizer.token_to_id)
    punct_id_tensor = torch.tensor(sorted(tokenizer.punct_ids), dtype=torch.long)

    if mode == "binary":
        model = KimiLinearKDA(
            vocab_size=vocab_size,
            num_layers=1,
            d_model=64,
            num_heads=4,
            mlp_hidden=192,
            conv_kernel=4,
            output_dim=1,
        )
        # Load pretrained backbone (embed, layers, final_norm)
        src_state = pretrained_ntp.state_dict()
        tgt_state = model.state_dict()
        for k in tgt_state:
            if not k.startswith("classifier."):
                tgt_state[k] = src_state[k].clone()
        # Warm-start binary head from contrast of punct vs non-punct LM head rows
        with torch.no_grad():
            lm_w = pretrained_ntp.classifier.weight  # (V, D)
            lm_b = pretrained_ntp.classifier.bias    # (V,)
            is_punct = torch.zeros(vocab_size, dtype=torch.bool)
            is_punct[punct_id_tensor] = True
            tgt_state["classifier.weight"].copy_(
                (lm_w[is_punct].mean(dim=0) - lm_w[~is_punct].mean(dim=0)).unsqueeze(0)
            )
            tgt_state["classifier.bias"].copy_(
                (lm_b[is_punct].mean() - lm_b[~is_punct].mean() - 2.0).unsqueeze(0)
            )
        model.load_state_dict(tgt_state)
    else:
        model = KimiLinearKDA(
            vocab_size=vocab_size,
            num_layers=1,
            d_model=64,
            num_heads=4,
            mlp_hidden=192,
            conv_kernel=4,
            output_dim=vocab_size,
        )
        model.load_state_dict(pretrained_ntp.state_dict())

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(train_loader))

    t0 = time.time()
    best_val_auc = -1.0
    best_state = None
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        ep_total = 0
        for bx, by, bnext in train_loader:
            optimizer.zero_grad()
            logits = model(bx)
            if mode == "next_token":
                loss = F.cross_entropy(logits.reshape(-1, vocab_size), bnext.reshape(-1))
            else:
                loss = F.binary_cross_entropy_with_logits(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_loss += float(loss.item()) * by.numel()
            ep_total += by.numel()

        val_probs, val_labels, _ = collect_punct_probs(model, val_loader, mode, punct_id_tensor)
        val_auc = compute_roc_auc(val_labels, val_probs)
        val_t, val_f1 = tune_threshold(val_probs, val_labels)
        avg_loss = ep_loss / max(1, ep_total)
        print(
            f"  [FT-{mode} Ep {ep}/{epochs}] Loss={avg_loss:.4f} | "
            f"Val AUC={val_auc:.4f} | Val F1={val_f1:.4f} (t={val_t:.2f})"
        )
        history.append(
            {
                "epoch": ep,
                "train_loss": round(avg_loss, 4),
                "val_roc_auc": round(val_auc, 4),
                "val_best_f1": round(val_f1, 4),
                "val_best_threshold": round(val_t, 3),
            }
        )
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    val_probs, val_labels, _ = collect_punct_probs(model, val_loader, mode, punct_id_tensor)
    best_t, best_val_f1 = tune_threshold(val_probs, val_labels)

    test_probs, test_labels, test_next = collect_punct_probs(model, test_loader, mode, punct_id_tensor)
    res_default = eval_binary_metrics(test_probs, test_labels, test_next, tokenizer, threshold=0.5)
    res_tuned = eval_binary_metrics(test_probs, test_labels, test_next, tokenizer, threshold=best_t)

    return model, {
        "mode": mode,
        "train_time_sec": round(time.time() - t0, 2),
        "val_best_threshold": round(best_t, 3),
        "val_best_f1": round(best_val_f1, 4),
        "test_at_0.50": res_default,
        "test_at_tuned_threshold": res_tuned,
        "history": history,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pretrain KDA on Gutenberg corpus & fine-tune on TinyShakespeare.")
    parser.add_argument("--corpus", type=str, default=str(DEFAULT_CORPUS))
    parser.add_argument("--token-cache", type=str, default=str(DEFAULT_TOKEN_CACHE))
    parser.add_argument("--tokenizer", type=str, default=str(DEFAULT_TOKENIZER))
    parser.add_argument("--shakespeare", type=str, default=str(DEFAULT_SHAKESPEARE))
    parser.add_argument("--pretrain-ckpt", type=str, default=str(DEFAULT_PRETRAIN_CKPT))
    parser.add_argument("--ft-ckpt", type=str, default=str(DEFAULT_FT_CKPT))
    parser.add_argument("--output", type=str, default=str(DEFAULT_METRICS_OUT))
    parser.add_argument("--skip-pretrain", action="store_true", help="Load existing --pretrain-ckpt instead of pretraining")
    parser.add_argument("--pretrain-epochs", type=int, default=1)
    parser.add_argument("--pretrain-max-steps", type=int, default=0, help="Optional cap on pretrain steps (0 = full epoch)")
    parser.add_argument("--pretrain-batch-size", type=int, default=1024)
    parser.add_argument("--pretrain-lr", type=float, default=4e-3)
    parser.add_argument("--ft-epochs", type=int, default=6)
    parser.add_argument("--ft-lr", type=float, default=3e-3)
    parser.add_argument("--threads", type=int, default=12)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    torch.manual_seed(42)

    tokenizer = PunctIsolatedBPETokenizer.load(args.tokenizer)
    vocab_size = len(tokenizer.token_to_id)
    punct_id_tensor = torch.tensor(sorted(tokenizer.punct_ids), dtype=torch.long)

    if args.skip_pretrain and Path(args.pretrain_ckpt).exists():
        pretrained_ntp = KimiLinearKDA(
            vocab_size=vocab_size, num_layers=1, d_model=64, num_heads=4, mlp_hidden=192, conv_kernel=4, output_dim=vocab_size
        )
        pretrained_ntp.load_state_dict(torch.load(args.pretrain_ckpt, map_location="cpu"))
        pretrain_info = {"skipped": True, "ckpt": args.pretrain_ckpt}
        print(f"[Pretrain] Loaded existing checkpoint {args.pretrain_ckpt}")
    else:
        corpus_tokens = encode_corpus_cached(Path(args.corpus), tokenizer, Path(args.token_cache))
        pretrained_ntp, pretrain_info = pretrain_ntp(
            corpus_tokens,
            vocab_size=vocab_size,
            seq_len=48,
            batch_size=args.pretrain_batch_size,
            epochs=args.pretrain_epochs,
            max_steps=args.pretrain_max_steps,
            lr=args.pretrain_lr,
            ckpt_path=Path(args.pretrain_ckpt),
        )

    # Zero-shot evaluation of pretrained NTP on TinyShakespeare test split
    shakespeare_text = Path(args.shakespeare).read_text(encoding="utf-8")
    sh_ids = tokenizer.encode(shakespeare_text)
    test_ids = sh_ids[int(len(sh_ids) * 0.85) :]
    x_test, y_test, next_test = build_sequences(test_ids, tokenizer.punct_ids, 48)
    test_loader = DataLoader(TensorDataset(x_test, y_test, next_test), batch_size=256, shuffle=False)
    zs_probs, zs_labels, zs_next = collect_punct_probs(pretrained_ntp, test_loader, "next_token", punct_id_tensor)
    zs_metrics = eval_binary_metrics(zs_probs, zs_labels, zs_next, tokenizer, threshold=0.5)
    print(
        f"\n[Zero-Shot Pretrained NTP -> TinyShakespeare Test] "
        f"AUC={zs_metrics['roc_auc']:.4f} | Acc={zs_metrics['accuracy']:.2%} | F1={zs_metrics['f1']:.2%}"
    )

    # Fine-tune in both binary and next_token modes
    print("\n--- Fine-Tuning Mode 1: Binary Punctuation Head (Val Threshold Tuned) ---")
    ft_bin_model, ft_bin_info = finetune_shakespeare(
        pretrained_ntp, tokenizer, Path(args.shakespeare), mode="binary", epochs=args.ft_epochs, lr=args.ft_lr
    )
    torch.save(ft_bin_model.state_dict(), args.ft_ckpt)

    print("\n--- Fine-Tuning Mode 2: Next-Token LM Head (Val Threshold Tuned) ---")
    _, ft_ntp_info = finetune_shakespeare(
        pretrained_ntp, tokenizer, Path(args.shakespeare), mode="next_token", epochs=args.ft_epochs, lr=args.ft_lr
    )

    baseline = json.loads(BASELINE_METRICS.read_text(encoding="utf-8"))["overall"] if BASELINE_METRICS.exists() else {}

    report = {
        "pretraining": pretrain_info,
        "zero_shot_test": zs_metrics,
        "finetune_binary": ft_bin_info,
        "finetune_next_token": ft_ntp_info,
        "baseline_metrics_json": baseline,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Print clean comparison table
    print("\n" + "=" * 86)
    print("  TinyShakespeare Test Comparison vs Baseline (results/metrics.json)")
    print("=" * 86)
    print(f"  {'Variant':<40} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'AUC':>7} {'Thr':>6}")
    print("-" * 86)
    rows = [
        ("Baseline Binary (metrics.json)", baseline, 0.50),
        ("Zero-Shot Pretrained NTP", zs_metrics, 0.50),
        ("Pretrained + FT Binary (t=0.50)", ft_bin_info["test_at_0.50"], 0.50),
        ("Pretrained + FT Binary (val-tuned)", ft_bin_info["test_at_tuned_threshold"], ft_bin_info["val_best_threshold"]),
        ("Pretrained + FT NTP (t=0.50)", ft_ntp_info["test_at_0.50"], 0.50),
        ("Pretrained + FT NTP (val-tuned)", ft_ntp_info["test_at_tuned_threshold"], ft_ntp_info["val_best_threshold"]),
    ]
    for name, m, thr in rows:
        if not m:
            continue
        print(
            f"  {name:<40} {m['accuracy']:>7.2%} {m['precision']:>7.2%} "
            f"{m['recall']:>7.2%} {m['f1']:>7.2%} {m['roc_auc']:>7.4f} {thr:>6.2f}"
        )
    print("=" * 86)
    print(f"Saved full report to {out_path}")


if __name__ == "__main__":
    main()
