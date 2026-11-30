import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

# When Python executes this file by path, sys.path[0] is .github/scripts,
# not the repository root. Add the project root so "src" is importable in CI.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.kda_model import KimiLinearKDA
from src.tokenizer import PunctIsolatedBPETokenizer


SEQ_LEN = 64
TRAIN_SAMPLE_COUNT = 16
TEST_SAMPLE_COUNT = 4
BATCH_SIZE = 4


def sample_windows(
    token_ids: list[int],
    starts: list[int],
    punct_ids: set[int],
    count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a deterministic, evenly spaced sample of real next-token examples."""
    if not starts:
        raise RuntimeError("Not enough TinyShakespeare tokens to build sequences.")

    sample_count = min(count, len(starts))
    indices = torch.linspace(0, len(starts) - 1, steps=sample_count).round().long().tolist()
    selected_starts = [starts[index] for index in indices]

    inputs = torch.tensor(
        [token_ids[start : start + SEQ_LEN] for start in selected_starts],
        dtype=torch.long,
    )
    targets = torch.tensor(
        [
            [1.0 if token_id in punct_ids else 0.0
             for token_id in token_ids[start + 1 : start + SEQ_LEN + 1]]
            for start in selected_starts
        ],
        dtype=torch.float32,
    )
    return inputs, targets


def main() -> None:
    print("=== GitHub Actions CPU TinyShakespeare smoke test ===", flush=True)
    print("Python:", sys.version, flush=True)
    print("PyTorch:", torch.__version__, flush=True)

    if torch.cuda.is_available():
        raise RuntimeError("This smoke test must run on CPU, but CUDA is available.")

    torch.set_num_threads(min(2, os.cpu_count() or 1))
    torch.manual_seed(42)

    data_path = REPO_ROOT / "data" / "tinyshakespeare.txt"
    tokenizer_path = REPO_ROOT / "results" / "tokenizer_512.json"
    for path in (data_path, tokenizer_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required smoke-test asset is missing: {path}")

    text = data_path.read_text(encoding="utf-8")
    tokenizer = PunctIsolatedBPETokenizer.load(tokenizer_path)
    token_ids = tokenizer.encode(text)
    vocab_size = len(tokenizer.token_to_id)

    if vocab_size != 512:
        raise RuntimeError(f"Expected the committed 512-token BPE vocabulary, got {vocab_size}.")
    if not token_ids:
        raise RuntimeError("TinyShakespeare tokenization produced no tokens.")
    if min(token_ids) < 0 or max(token_ids) >= vocab_size:
        raise RuntimeError("Tokenizer produced token IDs outside the model vocabulary.")

    split_index = int(len(token_ids) * 0.85)
    train_starts = list(range(0, split_index - SEQ_LEN, SEQ_LEN))
    test_starts = list(range(split_index, len(token_ids) - SEQ_LEN, SEQ_LEN))

    train_x, train_y = sample_windows(
        token_ids, train_starts, tokenizer.punct_ids, TRAIN_SAMPLE_COUNT
    )
    test_x, test_y = sample_windows(
        token_ids, test_starts, tokenizer.punct_ids, TEST_SAMPLE_COUNT
    )

    if train_y.min().item() == train_y.max().item():
        raise RuntimeError("Training sample contains only one target class.")
    if test_y.min().item() == test_y.max().item():
        raise RuntimeError("Test sample contains only one target class.")

    print(
        f"[Data] TinyShakespeare chars={len(text):,} | tokens={len(token_ids):,} "
        f"| vocab={vocab_size} | train_windows={len(train_starts):,} "
        f"| test_windows={len(test_starts):,}",
        flush=True,
    )
    print(
        f"[Sample] train={tuple(train_x.shape)} | test={tuple(test_x.shape)} "
        f"| train_punct_rate={train_y.mean().item():.2%} "
        f"| test_punct_rate={test_y.mean().item():.2%}",
        flush=True,
    )

    model = KimiLinearKDA(
        vocab_size=vocab_size,
        num_layers=1,
        d_model=32,
        num_heads=4,
        mlp_hidden=64,
        output_dim=1,
        dropout=0.0,
        chunk_size=16,
    ).cpu()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    initial_classifier = model.classifier.weight.detach().clone()
    model.train()
    train_losses = []
    for start in range(0, len(train_x), BATCH_SIZE):
        bx = train_x[start : start + BATCH_SIZE]
        by = train_y[start : start + BATCH_SIZE]

        optimizer.zero_grad(set_to_none=True)
        logits = model(bx)
        loss = F.binary_cross_entropy_with_logits(logits, by)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss: {loss.item()}")

        loss.backward()
        grad_count = sum(param.grad is not None for param in model.parameters())
        if grad_count == 0:
            raise RuntimeError("No parameter gradients were produced.")
        for name, param in model.named_parameters():
            if param.grad is not None and not torch.isfinite(param.grad).all():
                raise RuntimeError(f"Non-finite gradient in {name}")

        optimizer.step()
        train_losses.append(loss.item())

    if torch.equal(initial_classifier, model.classifier.weight.detach()):
        raise RuntimeError("Optimizer steps did not update the model classifier.")

    model.eval()
    with torch.no_grad():
        test_logits = model(test_x)
        test_loss = F.binary_cross_entropy_with_logits(test_logits, test_y)
    if not torch.isfinite(test_loss):
        raise RuntimeError(f"Non-finite test loss: {test_loss.item()}")

    parameter_count = sum(param.numel() for param in model.parameters())
    print(
        f"[Train] optimizer_steps={len(train_losses)} "
        f"| last_train_loss={train_losses[-1]:.6f} "
        f"| test_loss={test_loss.item():.6f} "
        f"| parameters={parameter_count:,} | gradients={grad_count}",
        flush=True,
    )
    print("CPU_SMOKE_TEST: PASS", flush=True)


if __name__ == "__main__":
    main()
