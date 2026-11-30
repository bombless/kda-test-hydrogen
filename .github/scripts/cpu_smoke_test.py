import os
import sys
from pathlib import Path

import torch

# When Python executes this file by path, sys.path[0] is .github/scripts,
# not the repository root. Add the project root so "src" is importable in CI.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.kda_model import KimiLinearKDA


def main() -> None:
    print("=== GitHub Actions CPU smoke test ===", flush=True)
    print("Python:", sys.version, flush=True)
    print("PyTorch:", torch.__version__, flush=True)

    if torch.cuda.is_available():
        raise RuntimeError("This smoke test must run on CPU, but CUDA is available.")

    torch.set_num_threads(min(2, os.cpu_count() or 1))
    torch.manual_seed(42)

    model = KimiLinearKDA(
        vocab_size=128,
        num_layers=1,
        d_model=32,
        num_heads=4,
        mlp_hidden=64,
        output_dim=1,
        dropout=0.0,
        chunk_size=8,
    ).cpu()

    tokens = torch.randint(0, 128, (2, 32), dtype=torch.long)
    targets = torch.randint(0, 2, (2, 32), dtype=torch.float32)

    model.train()
    logits = model(tokens)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite loss: {loss.item()}")

    loss.backward()

    grad_count = sum(param.grad is not None for param in model.parameters())
    if grad_count == 0:
        raise RuntimeError("No parameter gradients were produced.")

    for name, param in model.named_parameters():
        if param.grad is not None and not torch.isfinite(param.grad).all():
            raise RuntimeError(f"Non-finite gradient in {name}")

    parameter_count = sum(param.numel() for param in model.parameters())
    print(
        f"CPU forward/backward passed | loss={loss.item():.6f} "
        f"| parameters={parameter_count:,} | gradients={grad_count}",
        flush=True,
    )
    print("CPU_SMOKE_TEST: PASS", flush=True)


if __name__ == "__main__":
    main()
