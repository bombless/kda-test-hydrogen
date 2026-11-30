import os
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/bombless/kda-test-hydrogen.git"
REPO_BRANCH = "kaggle"
WORKDIR = Path("/kaggle/working/kda-test-hydrogen")

print("=== Kaggle CPU smoke test ===", flush=True)
print("Python:", sys.version, flush=True)

if WORKDIR.exists():
    import shutil
    shutil.rmtree(WORKDIR)

subprocess.run(
    ["git", "clone", "--depth", "1", "--branch", REPO_BRANCH, REPO_URL, str(WORKDIR)],
    check=True,
)
os.chdir(WORKDIR)

# The Kaggle base image may not include this lightweight transitive dependency.
subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "six"])

import torch
from src.kda_model import KimiLinearKDA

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

grad_count = sum(p.grad is not None for p in model.parameters())
if grad_count == 0:
    raise RuntimeError("No parameter gradients were produced.")
for name, param in model.named_parameters():
    if param.grad is not None and not torch.isfinite(param.grad).all():
        raise RuntimeError(f"Non-finite gradient in {name}")

print(f"CPU forward/backward passed | loss={loss.item():.6f} | parameters={sum(p.numel() for p in model.parameters()):,} | gradients={grad_count}", flush=True)
print("KAGGLE_CPU_SMOKE_TEST: PASS", flush=True)
