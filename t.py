"""Measure real throughput at larger batch sizes, with a CUDA memory guard.

Run: python t.py
Optional: python t.py --steps 3 --batch-factors 1 10 100
"""
from contextlib import nullcontext
import argparse
import gc
import time

import torch
import torch.nn.functional as F

from src.device_utils import describe_device, get_device, optimizer_step, synchronize
from src.kda_model import KimiLinearKDA

SEQ_LEN = 256
TOKENS_PER_EPOCH = 48_809_232
TOKENS_1GB_EPOCH = 489_193_472


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base-batch", type=int, default=64)
    p.add_argument("--batch-factors", type=int, nargs="+", default=[1, 10, 100])
    p.add_argument("--seq-len", type=int, default=SEQ_LEN, help="Sequence length (default: 256; notebook uses 128)")
    p.add_argument("--steps", type=int, default=3, help="Timed optimizer steps per batch size")
    p.add_argument("--chunk-size", type=int, default=16, help="KDA chunk size (1 = recurrent)")
    p.add_argument("--no-amp", action="store_true", help="Disable CUDA FP16 AMP")
    p.add_argument("--compile", action="store_true", help="Wrap model with torch.compile")
    p.add_argument("--no-profile", action="store_true", help="Disable end-of-run profiler telemetry")
    p.add_argument("--max-memory-fraction", type=float, default=0.80,
                   help="Skip a CUDA batch if its estimated extra memory exceeds this fraction of currently free VRAM")
    # Notebook kernels (e.g. Colab/Jupyter) add their own argv flags such as -f kernel.json.
    # Ignore unknown flags so running this file's code directly in a notebook also works.
    args, _unknown = p.parse_known_args()
    return args


def _train_step(model, optimizer, scaler, bx, by, device, use_amp: bool):
    """Run one forward + backward + optimizer step."""
    optimizer.zero_grad(set_to_none=True)
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.float16)
        if use_amp
        else nullcontext()
    )
    with amp_ctx:
        logits = model(bx)
        loss = F.cross_entropy(logits.reshape(-1, 512), by.reshape(-1))
    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        optimizer_step(optimizer, device)
    del logits, loss


def _set_kda_profile_stages(model, enabled: bool):
    for mod in model.modules():
        if hasattr(mod, "profile_stages"):
            mod.profile_stages = enabled


def _collect_telemetry(model, optimizer, scaler, batch_size: int, seq_len: int, device: torch.device, use_amp: bool):
    """Run 1 step with phase timing and torch.profiler to pinpoint bottlenecks."""
    print(f"\n=== Telemetry (batch={batch_size}, seq_len={seq_len}) ===")
    bx = torch.randint(0, 512, (batch_size, seq_len), device=device)
    by = torch.randint(0, 512, (batch_size, seq_len), device=device)

    amp_ctx = lambda: (
        torch.amp.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()
    )

    # 1. Exact phase breakdown (forward+loss / backward / optimizer)
    optimizer.zero_grad(set_to_none=True)
    synchronize(device)
    t0 = time.perf_counter()
    with amp_ctx():
        logits = model(bx)
        loss = F.cross_entropy(logits.reshape(-1, 512), by.reshape(-1))
    synchronize(device)
    t1 = time.perf_counter()
    if scaler is not None:
        scaler.scale(loss).backward()
    else:
        loss.backward()
    synchronize(device)
    t2 = time.perf_counter()
    if scaler is not None:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer_step(optimizer, device)
    synchronize(device)
    t3 = time.perf_counter()
    del logits, loss

    fwd_ms = (t1 - t0) * 1000
    bwd_ms = (t2 - t1) * 1000
    opt_ms = (t3 - t2) * 1000
    tot_ms = fwd_ms + bwd_ms + opt_ms
    print(
        f"Phase timing: total={tot_ms:.2f}ms | "
        f"fwd+loss={fwd_ms:.2f}ms ({fwd_ms/tot_ms:.1%}) | "
        f"bwd={bwd_ms:.2f}ms ({bwd_ms/tot_ms:.1%}) | "
        f"optim={opt_ms:.2f}ms ({opt_ms/tot_ms:.1%})"
    )

    # 2. torch.profiler stage & top-op breakdown
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    _set_kda_profile_stages(model, True)
    try:
        with torch.profiler.profile(activities=activities, record_shapes=False) as prof:
            optimizer.zero_grad(set_to_none=True)
            with torch.profiler.record_function("step/forward"):
                with amp_ctx():
                    logits = model(bx)
                    loss = F.cross_entropy(logits.reshape(-1, 512), by.reshape(-1))
            with torch.profiler.record_function("step/backward"):
                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
            with torch.profiler.record_function("step/optimizer"):
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer_step(optimizer, device)
            synchronize(device)
            del logits, loss
    finally:
        _set_kda_profile_stages(model, False)

    events = prof.key_averages()
    stage_events = [
        e for e in events if e.key.startswith("kda/") or e.key.startswith("step/")
    ]
    if stage_events:
        print("\nStage breakdown (forward KDA stages + step phases):")
        use_cuda = device.type == "cuda"
        header = f"{'Stage':<22} {'Calls':>6} {'CPU total(ms)':>14}"
        if use_cuda:
            header += f" {'CUDA total(ms)':>15}"
        print(header)
        for e in sorted(
            stage_events,
            key=lambda x: (x.device_time_total if use_cuda else x.cpu_time_total),
            reverse=True,
        ):
            line = f"{e.key:<22} {e.count:>6} {e.cpu_time_total/1000:>14.2f}"
            if use_cuda:
                line += f" {e.device_time_total/1000:>15.2f}"
            print(line)

    sort_key = "cuda_time_total" if device.type == "cuda" else "cpu_time_total"
    print(f"\nTop 15 ops by {sort_key}:")
    print(events.table(sort_by=sort_key, row_limit=15))

    del bx, by
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main():
    args = parse_args()
    device = get_device()
    use_amp = device.type == "cuda" and not args.no_amp
    seq_len = args.seq_len
    print(f"Using device: {describe_device(device)}")
    print(
        f"Sequence length: {seq_len}; chunk_size: {args.chunk_size}; "
        f"amp: {use_amp}; compile: {args.compile}; timed steps per size: {args.steps}"
    )
    if args.steps < 1 or args.base_batch < 1 or args.chunk_size < 1 or seq_len < 1:
        raise ValueError("--steps, --base-batch, --chunk-size, and --seq-len must be positive")

    model = KimiLinearKDA(
        vocab_size=512,
        num_layers=3,
        d_model=128,
        num_heads=8,
        mlp_hidden=384,
        output_dim=512,
        dropout=0.2,
        chunk_size=args.chunk_size,
    ).to(device)
    if args.compile:
        model = torch.compile(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-3)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    results = []
    baseline_extra_peak = None
    persistent_allocated = None

    for factor in args.batch_factors:
        if factor < 1:
            print(f"\n[SKIP] invalid batch factor: {factor}")
            continue
        batch_size = args.base_batch * factor
        print(f"\n=== batch={batch_size} ({factor}x) ===")

        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            if baseline_extra_peak is not None:
                estimated_extra = baseline_extra_peak * factor
                allowed = int(free_bytes * args.max_memory_fraction)
                if estimated_extra > allowed:
                    print(
                        f"[SKIP] conservative VRAM guard: estimated additional "
                        f"{estimated_extra / 1024**3:.2f} GiB, currently free "
                        f"{free_bytes / 1024**3:.2f} GiB "
                        f"(limit {args.max_memory_fraction:.0%})."
                    )
                    continue
            torch.cuda.reset_peak_memory_stats()

        bx = by = None
        try:
            bx = torch.randint(0, 512, (batch_size, seq_len), device=device)
            by = torch.randint(0, 512, (batch_size, seq_len), device=device)

            # One untimed warmup step initializes kernels and optimizer state.
            _train_step(model, optimizer, scaler, bx, by, device, use_amp)
            optimizer.zero_grad(set_to_none=True)
            synchronize(device)

            if device.type == "cuda":
                allocated_now = torch.cuda.memory_allocated()
                peak_now = torch.cuda.max_memory_allocated()
                if persistent_allocated is None:
                    persistent_allocated = allocated_now
                    baseline_extra_peak = max(1, peak_now - persistent_allocated)

            # Timed iterations use the same forward/backward/update path.
            synchronize(device)
            t0 = time.perf_counter()
            for _ in range(args.steps):
                _train_step(model, optimizer, scaler, bx, by, device, use_amp)
            synchronize(device)
            elapsed = time.perf_counter() - t0

            tokens = args.steps * batch_size * seq_len
            tok_s = tokens / elapsed
            epoch_48m_hours = TOKENS_PER_EPOCH / tok_s / 3600
            epoch_1gb_hours = TOKENS_1GB_EPOCH / tok_s / 3600
            peak_gib = (
                torch.cuda.max_memory_allocated() / 1024**3
                if device.type == "cuda" else float("nan")
            )
            results.append((batch_size, tok_s, epoch_48m_hours, epoch_1gb_hours, peak_gib))
            print(f"Elapsed: {elapsed:.2f}s for {tokens:,} tokens")
            print(f"Throughput: {tok_s:,.0f} tok/s")
            print(f"Estimated 48.8M-token epoch: {epoch_48m_hours:.2f} h | 1GB (489.2M-token) epoch: {epoch_1gb_hours:.2f} h")
            if device.type == "cuda":
                print(f"Peak allocated VRAM: {peak_gib:.2f} GiB")

        except torch.cuda.OutOfMemoryError:
            print("[OOM] This batch size does not fit in GPU memory; moving to the next size.")
            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                print(f"[OOM] {exc}")
                optimizer.zero_grad(set_to_none=True)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            else:
                raise
        finally:
            if bx is not None:
                del bx
            if by is not None:
                del by
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    print("\n=== Summary ===")
    if not results:
        print("No batch size completed successfully.")
        return
    base_rate = next((r[1] for r in results if r[0] == args.base_batch), results[0][1])
    print(f"{'Batch':>8} {'tok/s':>14} {'vs base':>10} {'48.8M(h)':>10} {'1GB(h)':>10} {'peak VRAM':>12}")
    for batch_size, tok_s, epoch_48m_h, epoch_1gb_h, peak_gib in results:
        vram = f"{peak_gib:.2f} GiB" if peak_gib == peak_gib else "n/a"
        print(f"{batch_size:>8,} {tok_s:>14,.0f} {tok_s/base_rate:>9.2f}x {epoch_48m_h:>10.2f} {epoch_1gb_h:>10.2f} {vram:>12}")
    print("\nNote: larger batches change optimizer updates per epoch if the dataset is fixed.")
    print("This benchmark uses synthetic GPU-resident tensors (no DataLoader/grad-clip/sync overhead);")
    print("real pretrain_finetune.py runs may be ~15-30% slower, especially at smaller batch/seq_len.")

    if not args.no_profile and device.type in ("cuda", "cpu"):
        best_batch = max(results, key=lambda r: r[1])[0]
        _collect_telemetry(model, optimizer, scaler, best_batch, seq_len, device, use_amp)


if __name__ == "__main__":
    main()
