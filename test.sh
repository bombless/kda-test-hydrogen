#!/usr/bin/env bash
set -euo pipefail

# Benchmark candidate (chunk_size, batch_size) combinations and write the fastest config to config.txt.
# Usage:
#   bash test.sh
#   LAYERS=2 SEQ_LEN=128 bash test.sh

LAYERS="${LAYERS:-1}"
D_MODEL="${D_MODEL:-128}"
NUM_HEADS="${NUM_HEADS:-8}"
MLP_HIDDEN="${MLP_HIDDEN:-384}"
SEQ_LEN="${SEQ_LEN:-128}"
STEPS="${STEPS:-3}"
CONFIG_OUT="${CONFIG_OUT:-config.txt}"

python - <<'PY'
import gc
import os
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F

from src.device_utils import describe_device, get_device, synchronize
from src.kda_model import KimiLinearKDA

layers = int(os.environ.get("LAYERS", 1))
d_model = int(os.environ.get("D_MODEL", 128))
num_heads = int(os.environ.get("NUM_HEADS", 8))
mlp_hidden = int(os.environ.get("MLP_HIDDEN", 384))
seq_len = int(os.environ.get("SEQ_LEN", 128))
steps = int(os.environ.get("STEPS", 3))
config_out = Path(os.environ.get("CONFIG_OUT", "config.txt"))

device = get_device()
use_amp = device.type == "cuda"
gpu_count = torch.cuda.device_count() if device.type == "cuda" else 1
nproc = max(1, gpu_count)

chunk_candidates = [16, 32, 64]
batch_candidates = [256, 512, 1024] if device.type == "cuda" else [64]

print(f"[Bench] Device: {describe_device(device)} | GPUs: {gpu_count}")
print(f"[Bench] Model: layers={layers}, d_model={d_model}, heads={num_heads}, mlp={mlp_hidden}, seq_len={seq_len}, amp={use_amp}")
print(f"[Bench] Testing chunk_size={chunk_candidates} x batch_size={batch_candidates} ({steps} steps each)...")
print("-" * 78)
print(f"{'chunk':>6} {'batch':>7} {'tok/s (1GPU)':>14} {'est 2GPU tok/s':>16} {'1GB(min)':>10} {'VRAM':>10}")
print("-" * 78)

results = []
for chunk_size in chunk_candidates:
    if seq_len % chunk_size != 0:
        continue
    for batch_size in batch_candidates:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        try:
            model = KimiLinearKDA(
                vocab_size=512,
                num_layers=layers,
                d_model=d_model,
                num_heads=num_heads,
                mlp_hidden=mlp_hidden,
                output_dim=512,
                dropout=0.1,
                chunk_size=chunk_size,
            ).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=4e-3)
            scaler = torch.amp.GradScaler("cuda") if use_amp else None

            bx = torch.randint(0, 512, (batch_size, seq_len), device=device)
            by = torch.randint(0, 512, (batch_size, seq_len), device=device)

            def one_step():
                optimizer.zero_grad(set_to_none=True)
                ctx = torch.amp.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()
                with ctx:
                    logits = model(bx)
                    loss = F.cross_entropy(logits.float().reshape(-1, 512), by.reshape(-1))
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

            # Warmup
            one_step()
            synchronize(device)

            t0 = time.perf_counter()
            for _ in range(steps):
                one_step()
            synchronize(device)
            elapsed = time.perf_counter() - t0

            toks = steps * batch_size * seq_len
            tok_s = toks / max(1e-6, elapsed)
            est_total_tok_s = tok_s * (1.85 if nproc >= 2 else 1.0)
            est_1gb_min = (489_189_202 / est_total_tok_s) / 60.0
            vram_gb = (
                torch.cuda.max_memory_allocated() / (1024 ** 3)
                if device.type == "cuda"
                else 0.0
            )
            results.append((tok_s, chunk_size, batch_size, est_total_tok_s, est_1gb_min, vram_gb))
            vram_str = f"{vram_gb:.2f} GiB" if device.type == "cuda" else "n/a"
            print(
                f"{chunk_size:>6} {batch_size:>7} {tok_s:>14,.0f} {est_total_tok_s:>16,.0f} "
                f"{est_1gb_min:>9.1f}m {vram_str:>10}"
            )
            del model, optimizer, scaler, bx, by
        except torch.cuda.OutOfMemoryError:
            print(f"{chunk_size:>6} {batch_size:>7} {'OOM (skipped)':>14}")
        except Exception as exc:
            print(f"{chunk_size:>6} {batch_size:>7} ERR: {exc}")

print("-" * 78)
if not results:
    raise SystemExit("No benchmark configuration succeeded!")

best = max(results, key=lambda r: r[0])
best_tok_s, best_chunk, best_batch, best_total_tok_s, best_1gb_min, best_vram = best
print(
    f"[Best] chunk_size={best_chunk}, batch_size={best_batch} | "
    f"1GPU={best_tok_s:,.0f} tok/s | Est {nproc}GPU={best_total_tok_s:,.0f} tok/s (~{best_1gb_min:.1f} min for 1GB)"
)

config_text = f"""# Auto-generated by test.sh
# Device: {describe_device(device)} | GPUs: {gpu_count}
# Best 1-GPU throughput: {best_tok_s:,.0f} tok/s | Est {nproc}-GPU: {best_total_tok_s:,.0f} tok/s (~{best_1gb_min:.1f} min / 1GB epoch)
NPROC={nproc}
LAYERS={layers}
D_MODEL={d_model}
NUM_HEADS={num_heads}
MLP_HIDDEN={mlp_hidden}
SEQ_LEN={seq_len}
CHUNK_SIZE={best_chunk}
PRETRAIN_BATCH_SIZE={best_batch}
PRETRAIN_EPOCHS=1
PRETRAIN_LR=4e-3
FT_EPOCHS=8
FT_BATCH_SIZE=128
FT_LR=2e-3
FT_DROPOUT=0.2
"""
config_out.write_text(config_text, encoding="utf-8", newline="\n")
print(f"[Saved] Optimal config written to {config_out}")
PY
