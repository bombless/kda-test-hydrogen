import time
import torch
import torch.nn.functional as F
from src.device_utils import describe_device, get_device, optimizer_step, synchronize
from src.kda_model import KimiLinearKDA

device = get_device()
print(f"Using device: {describe_device(device)}")

model = KimiLinearKDA(
    vocab_size=512,
    num_layers=3,
    d_model=128,
    num_heads=8,
    mlp_hidden=384,
    output_dim=512,
    dropout=0.2,
).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=4e-3)
bx = torch.randint(0, 512, (64, 256), device=device)
by = torch.randint(0, 512, (64, 256), device=device)

# warmup
F.cross_entropy(model(bx).reshape(-1, 512), by.reshape(-1)).backward()
optimizer_step(opt, device)
opt.zero_grad()
synchronize(device)

t0 = time.time()
steps = 5
for _ in range(steps):
    loss = F.cross_entropy(model(bx).reshape(-1, 512), by.reshape(-1))
    loss.backward()
    optimizer_step(opt, device)
    opt.zero_grad()
synchronize(device)

dt = time.time() - t0
tok_s = steps * 64 * 256 / dt
print(f"Throughput: {tok_s:,.0f} tok/s | Est. 48.8M tokens (1 epoch): {48809232 / tok_s / 3600:.2f} hours")
