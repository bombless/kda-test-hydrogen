"""Train and evaluate Kimi Linear (KDA) variants on TinyShakespeare next-token punctuation prediction."""

import argparse
import copy
import json
import math
import time
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from device_utils import describe_device, get_device, mark_step, optimizer_step
from kda_model import KimiLinearKDA
from tokenizer import PunctIsolatedBPETokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "tinyshakespeare.txt"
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


def focal_loss_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Binary Focal Loss operating on raw logits."""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    pt = probs * targets + (1.0 - probs) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    loss = alpha_t * ((1.0 - pt) ** gamma) * bce
    return loss.mean()


def compute_binary_metrics(
    labels_flat: torch.Tensor, probs_flat: torch.Tensor, threshold: float = 0.5
) -> dict:
    """Compute accuracy, precision, recall, F1, and confusion counts at a given threshold."""
    preds_flat = (probs_flat >= threshold).float()
    tp = int(((preds_flat == 1) & (labels_flat == 1)).sum().item())
    fp = int(((preds_flat == 1) & (labels_flat == 0)).sum().item())
    tn = int(((preds_flat == 0) & (labels_flat == 0)).sum().item())
    fn = int(((preds_flat == 0) & (labels_flat == 1)).sum().item())

    accuracy = (tp + tn) / max(1, tp + fp + tn + fn)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def search_best_f1_threshold(
    labels_flat: torch.Tensor, probs_flat: torch.Tensor
) -> tuple[float, dict]:
    """Grid-search decision threshold in [0.05, 0.95] to maximize F1 on validation set."""
    best_thresh = 0.5
    best_metrics = compute_binary_metrics(labels_flat, probs_flat, threshold=0.5)
    for step in range(5, 96):
        tau = step / 100.0
        m = compute_binary_metrics(labels_flat, probs_flat, threshold=tau)
        if m["f1"] > best_metrics["f1"]:
            best_thresh = tau
            best_metrics = m
    return best_thresh, best_metrics


def compute_per_punctuation(
    next_toks_flat: torch.Tensor,
    probs_flat: torch.Tensor,
    tokenizer: PunctIsolatedBPETokenizer,
    threshold: float = 0.5,
) -> list[dict]:
    """Compute per-punctuation recall and probability statistics at a given threshold."""
    preds_flat = (probs_flat >= threshold).float()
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
    per_punct.sort(key=lambda r: r["count"], reverse=True)
    return per_punct


@torch.no_grad()
@torch.no_grad()
@torch.no_grad()
def evaluate_loader(
    model: KimiLinearKDA,
    loader: DataLoader,
    task: str,
    vocab_size: int,
    punct_id_tensor: torch.Tensor,
) -> tuple[float, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """Run evaluation on a DataLoader and return unweighted BCE loss, probs, labels, next_toks, extra."""
    model.eval()
    device = next(model.parameters()).device
    all_logits, all_labels, all_next_toks = [], [], []
    for bx, by, bnext in loader:
        bx = bx.to(device)
        by = by.to(device)
        bnext = bnext.to(device)
        logits = model(bx)
        if task == "next_token":
            all_logits.append(logits.reshape(-1, vocab_size))
        else:
            all_logits.append(logits.reshape(-1))
        all_labels.append(by.reshape(-1))
        all_next_toks.append(bnext.reshape(-1))
        mark_step(device)

    logits_flat = torch.cat(all_logits)
    labels_flat = torch.cat(all_labels)
    next_toks_flat = torch.cat(all_next_toks)

    extra_eval = {}
    if task == "next_token":
        ce_loss = float(F.cross_entropy(logits_flat, next_toks_flat).item())
        lm_acc = float((logits_flat.argmax(dim=-1) == next_toks_flat).float().mean().item())
        probs_vocab = F.softmax(logits_flat, dim=-1)
        probs_flat = probs_vocab.index_select(-1, punct_id_tensor).sum(dim=-1)
        bce_loss = float(
            F.binary_cross_entropy(probs_flat.clamp(1e-7, 1.0 - 1e-7), labels_flat).item()
        )
        extra_eval = {
            "test_ce_loss": round(ce_loss, 4),
            "test_perplexity": round(math.exp(ce_loss), 4),
            "test_lm_accuracy": round(lm_acc, 4),
        }
    else:
        probs_flat = torch.sigmoid(logits_flat)
        bce_loss = float(F.binary_cross_entropy_with_logits(logits_flat, labels_flat).item())

    return bce_loss, probs_flat.cpu(), labels_flat.cpu(), next_toks_flat.cpu(), extra_eval


@torch.no_grad()
def evaluate_sliding_window(
    model: KimiLinearKDA,
    token_ids: list[int],
    punct_ids: set[int],
    seq_len: int,
    stride: int,
    batch_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate binary model with sliding window so tail tokens have full context."""
    model.eval()
    total = len(token_ids) - 1
    if total < seq_len:
        return torch.empty(0), torch.empty(0)

    windows, labels, keep_offsets = [], [], []
    start = 0
    while start + seq_len <= total:
        x_slice = token_ids[start : start + seq_len]
        next_slice = token_ids[start + 1 : start + 1 + seq_len]
        y_slice = [1.0 if tid in punct_ids else 0.0 for tid in next_slice]
        windows.append(x_slice)
        labels.append(y_slice)
        keep_offsets.append(0 if start == 0 else seq_len - stride)
        start += stride

    x_tensor = torch.tensor(windows, dtype=torch.long)
    y_tensor = torch.tensor(labels, dtype=torch.float32)

    device = next(model.parameters()).device
    all_probs, all_labels = [], []
    for i in range(0, len(x_tensor), batch_size):
        bx = x_tensor[i : i + batch_size].to(device)
        by = y_tensor[i : i + batch_size]
        probs = torch.sigmoid(model(bx)).cpu()
        for j in range(len(bx)):
            off = keep_offsets[i + j]
            all_probs.append(probs[j, off:])
            all_labels.append(by[j, off:])

    return torch.cat(all_probs), torch.cat(all_labels)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate Kimi Linear (KDA) variants.")
    parser.add_argument("--layers", type=int, default=1, help="Number of KDA+MLP blocks")
    parser.add_argument("--d-model", type=int, default=64, help="Latent space dimension (d_model)")
    parser.add_argument("--num-heads", type=int, default=4, help="Number of attention heads")
    parser.add_argument("--mlp-hidden", type=int, default=192, help="SwiGLU MLP hidden dimension")
    parser.add_argument("--vocab-size", type=int, default=512, help="BPE vocabulary size")
    parser.add_argument("--seq-len", type=int, default=48, help="Sequence window length")
    parser.add_argument("--epochs", type=int, default=6, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size")
    parser.add_argument("--lr", type=float, default=6e-3, help="Initial learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-2, help="AdamW weight decay")
    parser.add_argument("--dropout", type=float, default=0.0, help="Dropout probability")
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Fraction of train split reserved for validation (0 disables val split)",
    )
    parser.add_argument(
        "--loss-type",
        type=str,
        default="bce",
        choices=["bce", "focal"],
        help="Binary loss type: bce or focal",
    )
    parser.add_argument(
        "--pos-weight",
        type=str,
        default="1.0",
        help="Positive class weight for BCE ('auto' or float, e.g. '3.0')",
    )
    parser.add_argument("--focal-gamma", type=float, default=2.0, help="Focal loss gamma")
    parser.add_argument("--focal-alpha", type=float, default=0.25, help="Focal loss alpha")
    parser.add_argument(
        "--early-stopping",
        type=int,
        default=0,
        help="Early stopping patience in epochs (0 disables)",
    )
    parser.add_argument(
        "--monitor",
        type=str,
        default="val_loss",
        choices=["val_loss", "val_auc", "val_f1_opt"],
        help="Validation metric for checkpointing and early stopping",
    )
    parser.add_argument(
        "--eval-sliding",
        action="store_true",
        help="Also run sliding-window evaluation on test set",
    )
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
    test_split_idx = int(len(token_ids) * 0.85)
    full_train_ids = token_ids[:test_split_idx]
    test_ids = token_ids[test_split_idx:]

    if args.val_ratio > 0.0:
        val_split_idx = int(len(full_train_ids) * (1.0 - args.val_ratio))
        train_ids = full_train_ids[:val_split_idx]
        val_ids = full_train_ids[val_split_idx:]
    else:
        train_ids = full_train_ids
        val_ids = []

    seq_len = args.seq_len
    x_train, y_train, next_train = build_sequences(train_ids, tokenizer.punct_ids, seq_len)
    x_test, y_test, next_test = build_sequences(test_ids, tokenizer.punct_ids, seq_len)

    train_loader = DataLoader(
        TensorDataset(x_train, y_train, next_train), batch_size=args.batch_size, shuffle=True
    )
    test_loader = DataLoader(
        TensorDataset(x_test, y_test, next_test), batch_size=args.batch_size, shuffle=False
    )

    val_loader = None
    if val_ids:
        x_val, y_val, next_val = build_sequences(val_ids, tokenizer.punct_ids, seq_len)
        val_loader = DataLoader(
            TensorDataset(x_val, y_val, next_val), batch_size=args.batch_size, shuffle=False
        )

    device = get_device()
    print(f"[Device] Using {describe_device(device)}")

    pos_rate = float(y_train.mean().item())
    if args.pos_weight == "auto":
        pos_weight_val = (1.0 - pos_rate) / max(1e-6, pos_rate)
    else:
        pos_weight_val = float(args.pos_weight)
    pos_weight_tensor = torch.tensor([pos_weight_val], dtype=torch.float32, device=device)

    print(
        f"[Dataset] Total tokens={len(token_ids):,} | Train seqs={len(x_train):,} | "
        f"Val seqs={len(x_val) if val_loader else 0:,} | Test seqs={len(x_test):,} | "
        f"Punct rate={pos_rate:.2%} | seq_len={seq_len}"
    )

    # 2. Initialize Kimi Linear (KDA) model
    num_layers = args.layers
    d_model = args.d_model
    num_heads = args.num_heads
    mlp_hidden = args.mlp_hidden
    vocab_size = len(tokenizer.token_to_id)
    output_dim = vocab_size if args.task == "next_token" else 1
    punct_id_list = sorted(tokenizer.punct_ids)
    punct_id_tensor = torch.tensor(punct_id_list, dtype=torch.long, device=device)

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
        dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[Model] {arch_name} | layers={num_layers}, d_model={d_model}, heads={num_heads}, "
        f"head_dim={d_model // num_heads}, mlp_hidden={mlp_hidden}, dropout={args.dropout} | "
        f"Params={n_params:,}"
    )
    print(
        f"[TrainCfg] loss={args.loss_type}, pos_weight={pos_weight_val:.2f}, "
        f"lr={args.lr}, wd={args.weight_decay}, early_stop={args.early_stopping} ({args.monitor})"
    )

    # 3. Train
    epochs = args.epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs * len(train_loader))
    )

    best_score = float("inf") if args.monitor == "val_loss" else float("-inf")
    best_epoch = 0
    best_state = None
    best_val_thresh = 0.5
    patience_counter = 0

    train_history = []
    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        ep_correct = 0
        ep_lm_correct = 0
        ep_total = 0
        t_ep = time.time()

        for bx, by, bnext in train_loader:
            bx = bx.to(device)
            by = by.to(device)
            bnext = bnext.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            if args.task == "next_token":
                loss = F.cross_entropy(logits.reshape(-1, vocab_size), bnext.reshape(-1))
            elif args.loss_type == "focal":
                loss = focal_loss_with_logits(
                    logits, by, alpha=args.focal_alpha, gamma=args.focal_gamma
                )
            else:
                pw = pos_weight_tensor if pos_weight_val != 1.0 else None
                loss = F.binary_cross_entropy_with_logits(logits, by, pos_weight=pw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer_step(optimizer, device)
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

        val_msg = ""
        if val_loader is not None:
            val_loss, val_probs, val_labels, _, _ = evaluate_loader(
                model, val_loader, args.task, vocab_size, punct_id_tensor
            )
            val_auc = compute_roc_auc(val_labels, val_probs)
            val_m05 = compute_binary_metrics(val_labels, val_probs, threshold=0.5)
            val_opt_t, val_mopt = search_best_f1_threshold(val_labels, val_probs)
            hist_entry.update(
                {
                    "val_loss": round(val_loss, 4),
                    "val_auc": round(val_auc, 4),
                    "val_f1_05": val_m05["f1"],
                    "val_best_thresh": round(val_opt_t, 4),
                    "val_f1_opt": val_mopt["f1"],
                }
            )
            val_msg = (
                f" | ValLoss: {val_loss:.4f} | ValAUC: {val_auc:.4f} | "
                f"ValF1@0.5: {val_m05['f1']:.2%} | ValF1@{val_opt_t:.2f}: {val_mopt['f1']:.2%}"
            )

            score = (
                val_loss
                if args.monitor == "val_loss"
                else (val_auc if args.monitor == "val_auc" else val_mopt["f1"])
            )
            improved = score < best_score if args.monitor == "val_loss" else score > best_score
            if improved:
                best_score = score
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_val_thresh = val_opt_t
                patience_counter = 0
            else:
                patience_counter += 1

        if args.task == "next_token":
            lm_acc = ep_lm_correct / ep_total
            hist_entry["lm_accuracy"] = round(lm_acc, 4)
            print(
                f"  Epoch {epoch}/{epochs} | CE Loss: {avg_loss:.4f} | "
                f"LM Acc: {lm_acc:.2%} | Punct Acc: {acc:.2%}{val_msg} | Time: {elapsed:.1f}s"
            )
        else:
            print(
                f"  Epoch {epoch}/{epochs} | Loss: {avg_loss:.4f} | "
                f"Train Acc: {acc:.2%}{val_msg} | Time: {elapsed:.1f}s"
            )
        train_history.append(hist_entry)

        if args.early_stopping > 0 and val_loader is not None and patience_counter >= args.early_stopping:
            print(f"  [EarlyStopping] No improvement in {args.monitor} for {args.early_stopping} epochs. Stopping.")
            break

    if best_state is not None and (args.early_stopping > 0 or val_loader is not None):
        model.load_state_dict(best_state)
        print(f"  [Checkpoint] Restored best model from epoch {best_epoch} ({args.monitor}={best_score:.4f}, val_thresh={best_val_thresh:.2f})")

    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, model_path)

    # Recompute optimal threshold on validation set with restored best model
    if val_loader is not None:
        _, val_probs, val_labels, _, _ = evaluate_loader(
            model, val_loader, args.task, vocab_size, punct_id_tensor
        )
        best_val_thresh, val_opt_metrics = search_best_f1_threshold(val_labels, val_probs)
    else:
        best_val_thresh = 0.5
        val_opt_metrics = None

    # 4. Evaluate on test set & compute per-punctuation performance
    test_loss, probs_flat, labels_flat, next_toks_flat, extra_eval = evaluate_loader(
        model, test_loader, args.task, vocab_size, punct_id_tensor
    )
    roc_auc = compute_roc_auc(labels_flat, probs_flat)

    metrics_05 = compute_binary_metrics(labels_flat, probs_flat, threshold=0.5)
    metrics_opt = compute_binary_metrics(labels_flat, probs_flat, threshold=best_val_thresh)

    per_punct_05 = compute_per_punctuation(next_toks_flat, probs_flat, tokenizer, threshold=0.5)
    per_punct_opt = compute_per_punctuation(
        next_toks_flat, probs_flat, tokenizer, threshold=best_val_thresh
    )

    sliding_eval = None
    if args.eval_sliding and args.task == "binary":
        stride = max(1, seq_len // 2)
        s_probs, s_labels = evaluate_sliding_window(
            model, test_ids, tokenizer.punct_ids, seq_len=seq_len, stride=stride, batch_size=args.batch_size
        )
        if len(s_probs) > 0:
            sliding_eval = {
                "seq_len": seq_len,
                "stride": stride,
                "samples": int(s_labels.numel()),
                "roc_auc": round(compute_roc_auc(s_labels, s_probs), 4),
                "at_0_5": compute_binary_metrics(s_labels, s_probs, threshold=0.5),
                "at_val_opt": compute_binary_metrics(s_labels, s_probs, threshold=best_val_thresh),
            }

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
            "dropout": args.dropout,
            "params": n_params,
        },
        "training_config": {
            "epochs_run": len(train_history),
            "best_epoch": best_epoch if best_state is not None else len(train_history),
            "loss_type": args.loss_type,
            "pos_weight": round(pos_weight_val, 4),
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "early_stopping": args.early_stopping,
            "monitor": args.monitor,
            "val_ratio": args.val_ratio,
        },
        "dataset": {
            "name": "TinyShakespeare",
            "total_tokens": len(token_ids),
            "train_tokens": len(train_ids),
            "val_tokens": len(val_ids),
            "test_tokens": len(test_ids),
            "test_samples": int(labels_flat.numel()),
            "test_punct_rate": round(float(labels_flat.mean().item()), 4),
        },
        "overall": {
            "task": args.task,
            "test_loss": round(test_loss, 4),
            "accuracy": metrics_05["accuracy"],
            "precision": metrics_05["precision"],
            "recall": metrics_05["recall"],
            "f1": metrics_05["f1"],
            "roc_auc": round(roc_auc, 4),
            "tp": metrics_05["tp"],
            "fp": metrics_05["fp"],
            "tn": metrics_05["tn"],
            "fn": metrics_05["fn"],
            "train_time_sec": total_time,
            **extra_eval,
        },
        "optimal_threshold_eval": {
            "val_optimal_threshold": round(float(best_val_thresh), 4),
            "val_metrics": val_opt_metrics,
            "test_metrics": metrics_opt,
        },
        "train_history": train_history,
        "per_punctuation": per_punct_05,
        "per_punctuation_opt_threshold": per_punct_opt,
    }
    if sliding_eval is not None:
        results["sliding_window_eval"] = sliding_eval

    metrics_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # Print clear summary table to console
    print("\n" + "=" * 72)
    print(f"  {arch_name} — Test Results (TinyShakespeare)")
    print("=" * 72)
    print(
        f"  [Thresh=0.50] Acc: {metrics_05['accuracy']:.2%} | P: {metrics_05['precision']:.2%} | "
        f"R: {metrics_05['recall']:.2%} | F1: {metrics_05['f1']:.2%} | AUC: {roc_auc:.4f}"
    )
    print(
        f"  [Thresh={best_val_thresh:.2f}] Acc: {metrics_opt['accuracy']:.2%} | P: {metrics_opt['precision']:.2%} | "
        f"R: {metrics_opt['recall']:.2%} | F1: {metrics_opt['f1']:.2%} | AUC: {roc_auc:.4f}"
    )
    if sliding_eval is not None:
        s05 = sliding_eval["at_0_5"]
        sopt = sliding_eval["at_val_opt"]
        print(
            f"  [Sliding@{seq_len}] AUC: {sliding_eval['roc_auc']:.4f} | "
            f"F1@0.5: {s05['f1']:.2%} | F1@{best_val_thresh:.2f}: {sopt['f1']:.2%}"
        )
    print("-" * 72)
    print(f"  {'Sym':<5} {'Name':<13} {'Count':>7} {'TP':>6} {'FN':>6} {'Recall':>9} {'MeanProb':>10}")
    print("-" * 72)
    for row in per_punct_05:
        rec_str = f"{row['recall']:.2%}" if row["recall"] is not None else "N/A"
        prob_str = f"{row['mean_prob']:.2%}" if row["mean_prob"] is not None else "N/A"
        print(
            f"  {row['symbol']:<5} {row['name']:<13} {row['count']:>7} "
            f"{row['tp']:>6} {row['fn']:>6} {rec_str:>9} {prob_str:>10}"
        )
    print("=" * 72 + "\n")


if __name__ == "__main__":
    main()
