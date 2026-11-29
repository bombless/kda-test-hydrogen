"""Pretrain multi-layer chunkwise KDA (Next-Token LM) on Gutenberg corpus, then fine-tune on TinyShakespeare."""

from __future__ import annotations

import argparse
from array import array
from contextlib import nullcontext
import json
import math
import os
import time
import urllib.request
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler

try:
    from device_utils import describe_device, get_device, mark_step, optimizer_step, synchronize
    from kda_model import KimiLinearKDA
    from tokenizer import PunctIsolatedBPETokenizer
    from train_eval import (
        PUNCT_NAMES,
        TINYSHAKESPEARE_URL,
        build_sequences,
        compute_binary_metrics,
        compute_per_punctuation,
        compute_roc_auc,
        evaluate_sliding_window,
        search_best_f1_threshold,
    )
except ImportError:
    from src.device_utils import describe_device, get_device, mark_step, optimizer_step, synchronize
    from src.kda_model import KimiLinearKDA
    from src.tokenizer import PunctIsolatedBPETokenizer
    from src.train_eval import (
        PUNCT_NAMES,
        TINYSHAKESPEARE_URL,
        build_sequences,
        compute_binary_metrics,
        compute_per_punctuation,
        compute_roc_auc,
        evaluate_sliding_window,
        search_best_f1_threshold,
    )

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS = ROOT_DIR / "data" / "pretrain_corpus.txt"
DEFAULT_TOKEN_CACHE = ROOT_DIR / "data" / "pretrain_tokens.pt"
DEFAULT_SHAKESPEARE = ROOT_DIR / "data" / "tinyshakespeare.txt"
DEFAULT_TOKENIZER = ROOT_DIR / "results" / "tokenizer_512.json"
DEFAULT_PRETRAIN_CKPT = ROOT_DIR / "results" / "kda_pretrained_ntp.pt"
DEFAULT_FT_CKPT = ROOT_DIR / "results" / "kda_pretrained_ft.pt"
DEFAULT_METRICS_OUT = ROOT_DIR / "results" / "metrics_pretrained_ft.json"
BASELINE_METRICS = ROOT_DIR / "results" / "metrics.json"


def ensure_shakespeare(path: Path) -> str:
    """Load TinyShakespeare text, downloading it if missing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print(f"[Data] Downloading TinyShakespeare to {path}...")
        urllib.request.urlretrieve(TINYSHAKESPEARE_URL, path)
    return path.read_text(encoding="utf-8")


def ensure_tokenizer(tokenizer_path: Path, shakespeare_path: Path, vocab_size: int = 512) -> PunctIsolatedBPETokenizer:
    """Load existing PunctIsolatedBPETokenizer or train it on TinyShakespeare if missing."""
    if tokenizer_path.exists():
        return PunctIsolatedBPETokenizer.load(tokenizer_path)
    print(f"[Tokenizer] {tokenizer_path} not found; training vocab_size={vocab_size} on TinyShakespeare...")
    text = ensure_shakespeare(shakespeare_path)
    tok = PunctIsolatedBPETokenizer(vocab_size=vocab_size)
    tok.train(text)
    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(tokenizer_path)
    return tok


def load_or_encode_corpus(
    corpus_path: Path | None,
    tokenizer: PunctIsolatedBPETokenizer,
    cache_path: Path,
    force_retokenize: bool = False,
) -> torch.Tensor:
    """Load pre-tokenized .pt tensor if available, otherwise stream-encode corpus text and cache."""
    if cache_path.exists() and not force_retokenize:
        print(f"[Data] Loading pre-tokenized corpus from {cache_path}...")
        t0 = time.time()
        try:
            tensor_ids = torch.load(cache_path, map_location="cpu", weights_only=True)
        except TypeError:
            tensor_ids = torch.load(cache_path, map_location="cpu")
        print(
            f"[Data] Loaded {len(tensor_ids):,} tokens (dtype={tensor_ids.dtype}) "
            f"in {time.time() - t0:.1f}s"
        )
        return tensor_ids

    if corpus_path is None or not corpus_path.exists():
        raise FileNotFoundError(
            f"Neither token cache ({cache_path}) nor corpus text ({corpus_path}) exists."
        )

    total_bytes = corpus_path.stat().st_size
    print(f"[Data] Streaming & encoding {corpus_path} ({total_bytes / (1024 * 1024):.2f} MB)...")
    t0 = time.time()
    use_int16 = len(tokenizer.token_to_id) <= 32767
    arr_code = "h" if use_int16 else "i"
    torch_dtype = torch.int16 if use_int16 else torch.int32
    buf = array(arr_code)

    chunk_chars = 500_000
    bytes_read = 0
    with corpus_path.open("r", encoding="utf-8") as f:
        while True:
            chunk = f.read(chunk_chars)
            if not chunk:
                break
            if not chunk.endswith("\n"):
                chunk += f.readline()
            buf.extend(tokenizer.encode(chunk))
            bytes_read += len(chunk.encode("utf-8"))
            if len(buf) % 5_000_000 < 200_000 or bytes_read >= total_bytes:
                pct = min(1.0, bytes_read / max(1, total_bytes))
                print(f"  Encoded {pct:.1%} ({len(buf):,} tokens)...", flush=True)

    tensor_ids = torch.frombuffer(buf, dtype=torch_dtype).clone()
    del buf
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensor_ids, cache_path)
    print(
        f"[Data] Encoded {len(tensor_ids):,} tokens ({torch_dtype}) "
        f"in {time.time() - t0:.1f}s -> {cache_path}"
    )
    return tensor_ids


def _format_eta(seconds: float) -> str:
    """Format remaining seconds into a compact human-readable duration."""
    sec = max(0, int(round(seconds)))
    hours, rem = divmod(sec, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h{minutes:02d}m"
    if minutes > 0:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def _make_amp_context(device: torch.device, use_amp: bool):
    if use_amp and device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def pretrain_ntp(
    token_ids: torch.Tensor,
    vocab_size: int,
    device: torch.device,
    num_layers: int = 3,
    d_model: int = 128,
    num_heads: int = 8,
    mlp_hidden: int = 384,
    seq_len: int = 128,
    chunk_size: int = 16,
    dropout: float = 0.1,
    batch_size: int = 256,
    epochs: int = 1,
    max_steps: int = 0,
    lr: float = 4e-3,
    weight_decay: float = 1e-2,
    use_amp: bool = True,
    log_interval: int = 100,
    ckpt_path: Path = DEFAULT_PRETRAIN_CKPT,
    rank: int = 0,
    world_size: int = 1,
    local_rank: int = 0,
) -> tuple[KimiLinearKDA, dict]:
    """Next-Token Prediction pretraining on the filtered Gutenberg corpus."""
    n_seqs = (len(token_ids) - 1) // seq_len
    trimmed = token_ids[: n_seqs * seq_len + 1]
    xs = trimmed[:-1].view(n_seqs, seq_len)
    ys = trimmed[1:].view(n_seqs, seq_len)

    dataset = TensorDataset(xs, ys)
    sampler = (
        DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=42)
        if world_size > 1
        else None
    )
    pin_mem = device.type == "cuda"
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        drop_last=False,
        pin_memory=pin_mem,
    )
    total_steps = epochs * len(loader)
    if max_steps > 0:
        total_steps = min(total_steps, max_steps)

    model = KimiLinearKDA(
        vocab_size=vocab_size,
        num_layers=num_layers,
        d_model=d_model,
        num_heads=num_heads,
        mlp_hidden=mlp_hidden,
        conv_kernel=4,
        output_dim=vocab_size,
        dropout=dropout,
        chunk_size=chunk_size,
    ).to(device)
    train_model: torch.nn.Module = (
        DDP(model, device_ids=[local_rank], output_device=local_rank) if world_size > 1 else model
    )

    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(train_model.parameters(), lr=lr, weight_decay=weight_decay)
    warmup_steps = min(50, max(1, total_steps // 10))

    def _lr_lambda(cur_step: int) -> float:
        if cur_step < warmup_steps:
            return float(cur_step + 1) / float(warmup_steps)
        progress = float(cur_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    scaler = torch.amp.GradScaler("cuda") if (use_amp and device.type == "cuda") else None

    if rank == 0:
        print(
            f"[Pretrain] Model: layers={num_layers}, d_model={d_model}, heads={num_heads}, "
            f"mlp={mlp_hidden}, chunk={chunk_size}, params={n_params:,}"
        )
        print(
            f"[Pretrain] Sequences={n_seqs:,} ({n_seqs * seq_len:,} tokens) | "
            f"seq_len={seq_len} | batch_size={batch_size}x{world_size} | steps={total_steps:,} | "
            f"amp={scaler is not None}"
        )

    train_model.train()
    t0 = time.time()
    step = 0
    running_loss = 0.0
    running_loss_toks = 0
    running_correct = 0
    running_toks = 0
    nan_streak = 0
    last_log_t = t0
    history = []

    for ep in range(1, epochs + 1):
        if sampler is not None:
            sampler.set_epoch(ep)
        for bx, by in loader:
            bx = bx.to(device, non_blocking=pin_mem).long()
            by = by.to(device, non_blocking=pin_mem).long()
            optimizer.zero_grad(set_to_none=True)

            with _make_amp_context(device, use_amp):
                logits = train_model(bx)
                loss = F.cross_entropy(logits.float().reshape(-1, vocab_size), by.reshape(-1))

            loss_val = float(loss.item())
            if scaler is not None:
                scale_before = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(train_model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                did_step = scaler.get_scale() >= scale_before
            else:
                if not math.isfinite(loss_val):
                    raise RuntimeError(
                        f"Pretraining diverged at step {step + 1} (loss={loss_val}). "
                        "Try lowering --pretrain-lr."
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(train_model.parameters(), 1.0)
                optimizer_step(optimizer, device)
                did_step = True

            if did_step:
                scheduler.step()
            step += 1

            ntoks = by.numel()
            if math.isfinite(loss_val):
                running_loss += loss_val * ntoks
                running_loss_toks += ntoks
                nan_streak = 0
            else:
                nan_streak += 1
                if nan_streak >= 10:
                    raise RuntimeError(
                        f"Pretraining diverged for {nan_streak} consecutive steps (step {step}, loss={loss_val}). "
                        "Try lowering --pretrain-lr or passing --no-amp."
                    )
            with torch.no_grad():
                running_correct += int((logits.argmax(dim=-1) == by).sum().item())
            running_toks += ntoks

            if rank == 0 and (step % log_interval == 0 or step == total_steps):
                synchronize(device)
                now = time.time()
                avg_ce = running_loss / max(1, running_loss_toks) if running_loss_toks > 0 else float("nan")
                ppl = math.exp(min(avg_ce, 20.0)) if math.isfinite(avg_ce) else float("nan")
                lm_acc = running_correct / max(1, running_toks)
                elapsed = now - t0
                tok_s = (running_toks * world_size) / max(1e-6, now - last_log_t)
                eta_sec = (elapsed / max(1, step)) * max(0, total_steps - step)
                print(
                    f"  [Step {step:>6}/{total_steps}] CE={avg_ce:.4f} | PPL={ppl:.2f} | "
                    f"LM_Acc={lm_acc:.2%} | {tok_s:,.0f} tok/s (total) | "
                    f"Elapsed={elapsed:.1f}s | ETA={_format_eta(eta_sec)}",
                    flush=True,
                )
                history.append(
                    {
                        "step": step,
                        "epoch": ep,
                        "ce_loss": round(avg_ce, 4),
                        "perplexity": round(ppl, 2),
                        "lm_accuracy": round(lm_acc, 4),
                        "tok_per_sec": round(tok_s, 1),
                    }
                )
                running_loss = 0.0
                running_loss_toks = 0
                running_correct = 0
                running_toks = 0
                last_log_t = now

            if max_steps > 0 and step >= max_steps:
                break
        if max_steps > 0 and step >= max_steps:
            break

    if world_size > 1:
        dist.barrier()

    total_time = round(time.time() - t0, 2)
    if rank == 0:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save(cpu_state, ckpt_path)
        print(f"[Pretrain] Saved checkpoint to {ckpt_path} in {total_time:.1f}s")
    return model, {
        "pretrain_tokens": int(n_seqs * seq_len),
        "steps_completed": step,
        "batch_size": batch_size * world_size,
        "seq_len": seq_len,
        "train_time_sec": total_time,
        "history": history,
    }


@torch.no_grad()
def collect_punct_probs(
    model: KimiLinearKDA,
    loader: DataLoader,
    mode: str,
    punct_id_tensor: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collect predicted punctuation probabilities, binary labels, and next token IDs."""
    model.eval()
    all_probs, all_labels, all_next = [], [], []
    for bx, by, bnext in loader:
        bx = bx.to(device)
        logits = model(bx)
        if mode == "next_token":
            probs = F.softmax(logits.float(), dim=-1).index_select(-1, punct_id_tensor).sum(dim=-1)
        else:
            probs = torch.sigmoid(logits.float())
        all_probs.append(probs.reshape(-1).cpu())
        all_labels.append(by.reshape(-1).cpu())
        all_next.append(bnext.reshape(-1).cpu())
        mark_step(device)
    return torch.cat(all_probs), torch.cat(all_labels), torch.cat(all_next)


def eval_punctuation_suite(
    probs_flat: torch.Tensor,
    labels_flat: torch.Tensor,
    next_toks_flat: torch.Tensor,
    tokenizer: PunctIsolatedBPETokenizer,
    threshold: float,
) -> dict:
    """Compute BCE loss, ROC-AUC, binary metrics, and per-punctuation breakdown."""
    if not torch.isfinite(probs_flat).all():
        n_bad = int((~torch.isfinite(probs_flat)).sum().item())
        raise RuntimeError(
            f"eval_punctuation_suite received {n_bad}/{probs_flat.numel()} non-finite probabilities "
            "(model weights or activations diverged to NaN/Inf)."
        )
    test_loss = float(
        F.binary_cross_entropy(probs_flat.clamp(1e-7, 1.0 - 1e-7), labels_flat).item()
    )
    bm = compute_binary_metrics(labels_flat, probs_flat, threshold=threshold)
    roc_auc = compute_roc_auc(labels_flat, probs_flat)
    per_punct = compute_per_punctuation(next_toks_flat, probs_flat, tokenizer, threshold=threshold)
    return {
        "threshold": bm["threshold"],
        "test_loss": round(test_loss, 4),
        "accuracy": bm["accuracy"],
        "precision": bm["precision"],
        "recall": bm["recall"],
        "f1": bm["f1"],
        "roc_auc": round(roc_auc, 4),
        "tp": bm["tp"],
        "fp": bm["fp"],
        "tn": bm["tn"],
        "fn": bm["fn"],
        "per_punctuation": per_punct,
    }


def finetune_shakespeare(
    pretrained_ntp: KimiLinearKDA,
    tokenizer: PunctIsolatedBPETokenizer,
    shakespeare_text: str,
    device: torch.device,
    mode: str = "binary",
    epochs: int = 8,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    dropout: float = 0.2,
    seq_len: int = 128,
    batch_size: int = 128,
    chunk_size: int = 16,
    pos_weight: float = 1.0,
    use_amp: bool = True,
    eval_sliding: bool = True,
) -> tuple[KimiLinearKDA, dict]:
    """Fine-tune pretrained KDA on TinyShakespeare (75% train / 10% val / 15% test) with val threshold tuning."""
    token_ids = tokenizer.encode(shakespeare_text)

    # Exact same 15% test split as train_eval.py; split first 85% into 75% train + 10% val
    train_end = int(len(token_ids) * 0.75)
    val_end = int(len(token_ids) * 0.85)
    ft_train_ids = token_ids[:train_end]
    val_ids = token_ids[train_end:val_end]
    test_ids = token_ids[val_end:]

    x_train, y_train, next_train = build_sequences(ft_train_ids, tokenizer.punct_ids, seq_len)
    x_val, y_val, next_val = build_sequences(val_ids, tokenizer.punct_ids, seq_len)
    x_test, y_test, next_test = build_sequences(test_ids, tokenizer.punct_ids, seq_len)

    train_loader = DataLoader(TensorDataset(x_train, y_train, next_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(x_val, y_val, next_val), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(TensorDataset(x_test, y_test, next_test), batch_size=batch_size, shuffle=False)

    vocab_size = len(tokenizer.token_to_id)
    punct_id_tensor = torch.tensor(sorted(tokenizer.punct_ids), dtype=torch.long, device=device)

    out_dim = 1 if mode == "binary" else vocab_size
    model = KimiLinearKDA(
        vocab_size=vocab_size,
        num_layers=pretrained_ntp.num_layers,
        d_model=pretrained_ntp.d_model,
        num_heads=pretrained_ntp.num_heads,
        mlp_hidden=pretrained_ntp.mlp_hidden,
        conv_kernel=4,
        output_dim=out_dim,
        dropout=dropout,
        chunk_size=chunk_size,
    ).to(device)

    src_state = {k: v.detach().cpu() for k, v in pretrained_ntp.state_dict().items()}
    if mode == "binary":
        tgt_state = model.state_dict()
        for k in tgt_state:
            if not k.startswith("classifier."):
                tgt_state[k] = src_state[k].clone().to(device)
        # Warm-start binary head from contrast of punct vs non-punct LM head rows
        with torch.no_grad():
            lm_w = src_state["classifier.weight"]  # (V, D)
            lm_b = src_state["classifier.bias"]    # (V,)
            is_punct = torch.zeros(vocab_size, dtype=torch.bool)
            is_punct[sorted(tokenizer.punct_ids)] = True
            tgt_state["classifier.weight"].copy_(
                (lm_w[is_punct].mean(dim=0) - lm_w[~is_punct].mean(dim=0)).unsqueeze(0).to(device)
            )
            tgt_state["classifier.bias"].copy_(
                (lm_b[is_punct].mean() - lm_b[~is_punct].mean() - 2.0).unsqueeze(0).to(device)
            )
        model.load_state_dict(tgt_state)
    else:
        model.load_state_dict({k: v.to(device) for k, v in src_state.items()})

    pw_tensor = torch.tensor([pos_weight], dtype=torch.float32, device=device) if pos_weight != 1.0 else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs * len(train_loader))
    )
    scaler = torch.amp.GradScaler("cuda") if (use_amp and device.type == "cuda") else None

    t0 = time.time()
    best_val_auc = -1.0
    best_state = None
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        ep_total = 0
        for bx, by, bnext in train_loader:
            bx = bx.to(device)
            by = by.to(device)
            bnext = bnext.to(device)
            optimizer.zero_grad(set_to_none=True)

            with _make_amp_context(device, use_amp):
                logits = model(bx)
                if mode == "next_token":
                    loss = F.cross_entropy(logits.float().reshape(-1, vocab_size), bnext.reshape(-1))
                else:
                    loss = F.binary_cross_entropy_with_logits(logits.float(), by, pos_weight=pw_tensor)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer_step(optimizer, device)

            scheduler.step()
            ep_loss += float(loss.item()) * by.numel()
            ep_total += by.numel()

        val_probs, val_labels, _ = collect_punct_probs(model, val_loader, mode, punct_id_tensor, device)
        val_auc = compute_roc_auc(val_labels, val_probs)
        val_t, val_m = search_best_f1_threshold(val_labels, val_probs)
        val_f1 = val_m["f1"]
        avg_loss = ep_loss / max(1, ep_total)
        print(
            f"  [FT-{mode} Ep {ep}/{epochs}] Loss={avg_loss:.4f} | "
            f"Val AUC={val_auc:.4f} | Val F1={val_f1:.2%} (t={val_t:.2f})"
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
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    val_probs, val_labels, _ = collect_punct_probs(model, val_loader, mode, punct_id_tensor, device)
    best_t, val_m = search_best_f1_threshold(val_labels, val_probs)

    test_probs, test_labels, test_next = collect_punct_probs(model, test_loader, mode, punct_id_tensor, device)
    res_default = eval_punctuation_suite(test_probs, test_labels, test_next, tokenizer, threshold=0.5)
    res_tuned = eval_punctuation_suite(test_probs, test_labels, test_next, tokenizer, threshold=best_t)

    sliding_eval = None
    if eval_sliding and mode == "binary":
        stride = max(1, seq_len // 2)
        s_probs, s_labels = evaluate_sliding_window(
            model, test_ids, tokenizer.punct_ids, seq_len=seq_len, stride=stride, batch_size=batch_size
        )
        if len(s_probs) > 0:
            sliding_eval = {
                "seq_len": seq_len,
                "stride": stride,
                "samples": int(s_labels.numel()),
                "roc_auc": round(compute_roc_auc(s_labels, s_probs), 4),
                "at_0_5": compute_binary_metrics(s_labels, s_probs, threshold=0.5),
                "at_val_opt": compute_binary_metrics(s_labels, s_probs, threshold=best_t),
            }

    return model, {
        "mode": mode,
        "train_time_sec": round(time.time() - t0, 2),
        "val_best_threshold": round(best_t, 3),
        "val_best_f1": round(val_m["f1"], 4),
        "test_at_0.50": res_default,
        "test_at_tuned_threshold": res_tuned,
        "sliding_window_eval": sliding_eval,
        "history": history,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pretrain multi-layer KDA on Gutenberg corpus & fine-tune on TinyShakespeare."
    )
    parser.add_argument("--corpus", type=str, default=str(DEFAULT_CORPUS), help="Path to pretrain_corpus.txt")
    parser.add_argument("--token-cache", type=str, default=str(DEFAULT_TOKEN_CACHE), help="Path to pretrain_tokens.pt")
    parser.add_argument("--force-retokenize", action="store_true", help="Ignore existing --token-cache and re-encode --corpus")
    parser.add_argument("--tokenizer", type=str, default=str(DEFAULT_TOKENIZER), help="Path to tokenizer_512.json")
    parser.add_argument("--shakespeare", type=str, default=str(DEFAULT_SHAKESPEARE), help="Path to tinyshakespeare.txt")
    parser.add_argument("--pretrain-ckpt", type=str, default=str(DEFAULT_PRETRAIN_CKPT))
    parser.add_argument("--ft-ckpt", type=str, default=str(DEFAULT_FT_CKPT))
    parser.add_argument("--output", type=str, default=str(DEFAULT_METRICS_OUT))
    parser.add_argument("--skip-pretrain", action="store_true", help="Load existing --pretrain-ckpt instead of pretraining")

    # Model architecture (matches kda-big-h defaults)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--mlp-hidden", type=int, default=384)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--chunk-size", type=int, default=16)

    # Pretraining hyperparameters
    parser.add_argument("--pretrain-epochs", type=int, default=1)
    parser.add_argument("--pretrain-max-steps", type=int, default=0, help="Optional cap on pretrain steps (0 = full)")
    parser.add_argument("--pretrain-batch-size", type=int, default=256)
    parser.add_argument("--pretrain-lr", type=float, default=4e-3)
    parser.add_argument("--pretrain-dropout", type=float, default=0.1)
    parser.add_argument("--log-interval", type=int, default=100)

    # Fine-tuning hyperparameters
    parser.add_argument("--ft-epochs", type=int, default=8)
    parser.add_argument("--ft-batch-size", type=int, default=128)
    parser.add_argument("--ft-lr", type=float, default=2e-3)
    parser.add_argument("--ft-dropout", type=float, default=0.2)
    parser.add_argument("--pos-weight", type=float, default=1.0)
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA FP16 AMP")
    parser.add_argument("--threads", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    is_ddp = world_size > 1 and torch.cuda.is_available()

    if is_ddp:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        world_size = 1
        rank = 0
        local_rank = 0
        device = get_device()

    torch.manual_seed(42 + rank)
    use_amp = not args.no_amp
    if rank == 0:
        print(f"[Device] Using {describe_device(device)} (world_size={world_size})")

    shakespeare_path = Path(args.shakespeare)
    shakespeare_text = ensure_shakespeare(shakespeare_path) if rank == 0 else ""
    if is_ddp:
        dist.barrier()
        if rank != 0:
            shakespeare_text = shakespeare_path.read_text(encoding="utf-8")
    tokenizer = ensure_tokenizer(Path(args.tokenizer), shakespeare_path, vocab_size=512)
    vocab_size = len(tokenizer.token_to_id)
    punct_id_tensor = torch.tensor(sorted(tokenizer.punct_ids), dtype=torch.long, device=device)

    if args.skip_pretrain and Path(args.pretrain_ckpt).exists():
        pretrained_ntp = KimiLinearKDA(
            vocab_size=vocab_size,
            num_layers=args.layers,
            d_model=args.d_model,
            num_heads=args.num_heads,
            mlp_hidden=args.mlp_hidden,
            conv_kernel=4,
            output_dim=vocab_size,
            dropout=args.pretrain_dropout,
            chunk_size=args.chunk_size,
        ).to(device)
        pretrained_ntp.load_state_dict(torch.load(args.pretrain_ckpt, map_location=device))
        pretrain_info = {"skipped": True, "ckpt": args.pretrain_ckpt}
        if rank == 0:
            print(f"[Pretrain] Loaded existing checkpoint {args.pretrain_ckpt}")
    else:
        corpus_tokens = load_or_encode_corpus(
            Path(args.corpus) if args.corpus else None,
            tokenizer,
            Path(args.token_cache),
            force_retokenize=args.force_retokenize,
        )
        pretrained_ntp, pretrain_info = pretrain_ntp(
            corpus_tokens,
            vocab_size=vocab_size,
            device=device,
            num_layers=args.layers,
            d_model=args.d_model,
            num_heads=args.num_heads,
            mlp_hidden=args.mlp_hidden,
            seq_len=args.seq_len,
            chunk_size=args.chunk_size,
            dropout=args.pretrain_dropout,
            batch_size=args.pretrain_batch_size,
            epochs=args.pretrain_epochs,
            max_steps=args.pretrain_max_steps,
            lr=args.pretrain_lr,
            use_amp=use_amp,
            log_interval=args.log_interval,
            ckpt_path=Path(args.pretrain_ckpt),
            rank=rank,
            world_size=world_size,
            local_rank=local_rank,
        )

    if rank != 0:
        if is_ddp:
            dist.destroy_process_group()
        return

    # Zero-shot evaluation of pretrained NTP on TinyShakespeare test split
    sh_ids = tokenizer.encode(shakespeare_text)
    test_ids = sh_ids[int(len(sh_ids) * 0.85) :]
    x_test, y_test, next_test = build_sequences(test_ids, tokenizer.punct_ids, args.seq_len)
    test_loader = DataLoader(TensorDataset(x_test, y_test, next_test), batch_size=args.ft_batch_size, shuffle=False)
    zs_probs, zs_labels, zs_next = collect_punct_probs(
        pretrained_ntp, test_loader, "next_token", punct_id_tensor, device
    )
    zs_metrics = eval_punctuation_suite(zs_probs, zs_labels, zs_next, tokenizer, threshold=0.5)
    print(
        f"\n[Zero-Shot Pretrained NTP -> TinyShakespeare Test] "
        f"AUC={zs_metrics['roc_auc']:.4f} | Acc={zs_metrics['accuracy']:.2%} | F1={zs_metrics['f1']:.2%}"
    )

    # Fine-tune in both binary and next_token modes
    print("\n--- Fine-Tuning Mode 1: Binary Punctuation Head (Val Threshold Tuned) ---")
    ft_bin_model, ft_bin_info = finetune_shakespeare(
        pretrained_ntp,
        tokenizer,
        shakespeare_text,
        device=device,
        mode="binary",
        epochs=args.ft_epochs,
        lr=args.ft_lr,
        dropout=args.ft_dropout,
        seq_len=args.seq_len,
        batch_size=args.ft_batch_size,
        chunk_size=args.chunk_size,
        pos_weight=args.pos_weight,
        use_amp=use_amp,
    )
    Path(args.ft_ckpt).parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in ft_bin_model.state_dict().items()}, args.ft_ckpt)

    print("\n--- Fine-Tuning Mode 2: Next-Token LM Head (Val Threshold Tuned) ---")
    _, ft_ntp_info = finetune_shakespeare(
        pretrained_ntp,
        tokenizer,
        shakespeare_text,
        device=device,
        mode="next_token",
        epochs=args.ft_epochs,
        lr=args.ft_lr,
        dropout=args.ft_dropout,
        seq_len=args.seq_len,
        batch_size=args.ft_batch_size,
        chunk_size=args.chunk_size,
        use_amp=use_amp,
        eval_sliding=False,
    )

    baseline = json.loads(BASELINE_METRICS.read_text(encoding="utf-8"))["overall"] if BASELINE_METRICS.exists() else {}
    big_scratch_path = ROOT_DIR / "results" / "metrics_exp4b_3L_d128.json"
    big_scratch = (
        json.loads(big_scratch_path.read_text(encoding="utf-8"))["overall"]
        if big_scratch_path.exists()
        else {}
    )

    report = {
        "architecture": {
            "layers": args.layers,
            "d_model": args.d_model,
            "num_heads": args.num_heads,
            "mlp_hidden": args.mlp_hidden,
            "seq_len": args.seq_len,
            "chunk_size": args.chunk_size,
            "vocab_size": vocab_size,
            "params": sum(p.numel() for p in ft_bin_model.parameters()),
        },
        "pretraining": pretrain_info,
        "zero_shot_test": zs_metrics,
        "finetune_binary": ft_bin_info,
        "finetune_next_token": ft_ntp_info,
        "baseline_metrics_json": baseline,
        "scratch_3L_d128_json": big_scratch,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Print clean comparison table
    print("\n" + "=" * 88)
    print("  TinyShakespeare Test Comparison (Punctuation Prediction)")
    print("=" * 88)
    print(f"  {'Variant':<42} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'AUC':>7} {'Thr':>6}")
    print("-" * 88)
    rows = [
        ("Baseline 1L-d64 Scratch (metrics.json)", baseline, 0.50),
        ("3L-d128 Scratch (metrics_exp4b)", big_scratch, 0.50),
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
            f"  {name:<42} {m['accuracy']:>7.2%} {m['precision']:>7.2%} "
            f"{m['recall']:>7.2%} {m['f1']:>7.2%} {m['roc_auc']:>7.4f} {thr:>6.2f}"
        )
    print("=" * 88)
    print(f"Saved full report to {out_path}")
    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
