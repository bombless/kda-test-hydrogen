"""1-Layer Kimi Linear (Kimi Delta Attention) model for next-token punctuation classification."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(norm + self.eps) * self.weight


class CausalShortConv1d(nn.Module):
    """Depthwise causal 1D convolution used in Kimi Linear KDA projections."""

    def __init__(self, dim: int, kernel_size: int = 4):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(
            dim,
            dim,
            kernel_size=kernel_size,
            groups=dim,
            padding=kernel_size - 1,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        y = self.conv(x.transpose(1, 2))
        if self.kernel_size > 1:
            y = y[:, :, : -(self.kernel_size - 1)]
        return F.silu(y.transpose(1, 2))


class KimiDeltaAttention(nn.Module):
    """Kimi Delta Attention (KDA) with channel-wise decay gate alpha_t and delta update beta_t.

    Recurrence per step t:
        S_decayed = Diag(alpha_t) @ S_{t-1}
        S_t = (I - beta_t k_t k_t^T) S_decayed + beta_t k_t v_t^T
            = S_decayed + beta_t * k_t @ (v_t - k_t^T S_decayed)^T
        o_t = q_t^T S_t
    """

    def __init__(self, d_model: int, num_heads: int = 4, conv_kernel: int = 4):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)

        self.q_conv = CausalShortConv1d(d_model, kernel_size=conv_kernel)
        self.k_conv = CausalShortConv1d(d_model, kernel_size=conv_kernel)
        self.v_conv = CausalShortConv1d(d_model, kernel_size=conv_kernel)

        # Channel-wise forget/decay gate alpha_t in (0, 1)^{H x d_k}
        self.alpha_proj = nn.Linear(d_model, d_model, bias=True)
        nn.init.constant_(self.alpha_proj.bias, 1.5)  # bias toward retaining history initially

        # Scalar delta-rule update rate beta_t in (0, 1)^H
        self.beta_proj = nn.Linear(d_model, num_heads, bias=True)

        # Output gate g_t and per-head RMSNorm (Kimi Linear design)
        self.g_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_norm = RMSNorm(self.head_dim)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        q = self.q_conv(self.q_proj(x)).view(bsz, seq_len, self.num_heads, self.head_dim)
        k = self.k_conv(self.k_proj(x)).view(bsz, seq_len, self.num_heads, self.head_dim)
        v = self.v_conv(self.v_proj(x)).view(bsz, seq_len, self.num_heads, self.head_dim)

        # L2-normalize q and k per head for delta-rule stability
        q = F.normalize(q, p=2.0, dim=-1, eps=1e-6)
        k = F.normalize(k, p=2.0, dim=-1, eps=1e-6)

        # Channel-wise decay alpha_t: (B, T, H, d_k)
        alpha = torch.sigmoid(self.alpha_proj(x)).view(
            bsz, seq_len, self.num_heads, self.head_dim
        )
        # Scalar update strength beta_t: (B, T, H)
        beta = torch.sigmoid(self.beta_proj(x))
        # Output gate g_t: (B, T, H, d_k)
        g = torch.sigmoid(self.g_proj(x)).view(
            bsz, seq_len, self.num_heads, self.head_dim
        )

        # Recurrent matrix-valued state S: (B, H, d_k, d_v)
        state = x.new_zeros(bsz, self.num_heads, self.head_dim, self.head_dim)
        alpha_u = alpha.unsqueeze(-1)  # (B, T, H, d_k, 1)
        beta_u = beta.unsqueeze(-1)    # (B, T, H, 1)
        outputs = []

        for t in range(seq_len):
            q_t = q[:, t].unsqueeze(-2)    # (B, H, 1, d_k)
            k_t = k[:, t]                  # (B, H, d_k)
            v_t = v[:, t]                  # (B, H, d_v)

            # Channel-wise decay: Diag(alpha_t) @ S_{t-1}
            decayed_state = state * alpha_u[:, t]

            # Delta rule retrieval: k_t^T @ S_decayed -> (B, H, d_v)
            retrieved = torch.matmul(k_t.unsqueeze(-2), decayed_state).squeeze(-2)
            delta = (v_t - retrieved) * beta_u[:, t]

            # Rank-1 update: S_t = S_decayed + k_t @ delta^T
            state = decayed_state + torch.matmul(k_t.unsqueeze(-1), delta.unsqueeze(-2))

            # Readout: o_t = q_t^T @ S_t -> (B, H, d_v)
            outputs.append(torch.matmul(q_t, state).squeeze(-2))

        out = torch.stack(outputs, dim=1)  # (B, T, H, d_k)
        out = self.o_norm(out) * g
        out = out.reshape(bsz, seq_len, self.d_model)
        return self.o_proj(out)


class SwiGLUMLP(nn.Module):
    """SwiGLU feed-forward network used in Kimi Linear blocks."""

    def __init__(self, d_model: int, hidden_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.up_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class KimiLinearBlock(nn.Module):
    """Single Kimi Linear block: RMSNorm + KDA + residual, followed by RMSNorm + SwiGLU MLP + residual."""

    def __init__(
        self,
        d_model: int = 64,
        num_heads: int = 4,
        mlp_hidden: int = 192,
        conv_kernel: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.kda = KimiDeltaAttention(
            d_model=d_model, num_heads=num_heads, conv_kernel=conv_kernel
        )
        self.attn_drop = nn.Dropout(dropout)
        self.mlp_norm = RMSNorm(d_model)
        self.mlp = SwiGLUMLP(d_model=d_model, hidden_dim=mlp_hidden)
        self.mlp_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn_drop(self.kda(self.attn_norm(x)))
        x = x + self.mlp_drop(self.mlp(self.mlp_norm(x)))
        return x


class KimiLinearKDA(nn.Module):
    """Multi-layer Kimi Linear architecture (N KDA blocks + SwiGLU MLP) for binary or next-token classification."""

    def __init__(
        self,
        vocab_size: int = 512,
        num_layers: int = 1,
        d_model: int = 64,
        num_heads: int = 4,
        mlp_hidden: int = 192,
        conv_kernel: int = 4,
        output_dim: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_layers = num_layers
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.mlp_hidden = mlp_hidden
        self.output_dim = output_dim
        self.dropout = dropout

        self.embed = nn.Embedding(vocab_size, d_model)
        self.embed_drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            [
                KimiLinearBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    mlp_hidden=mlp_hidden,
                    conv_kernel=conv_kernel,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model)
        self.head_drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, output_dim)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_drop(self.embed(input_ids))
        for layer in self.layers:
            x = layer(x)
        x = self.head_drop(self.final_norm(x))
        logits = self.classifier(x)
        if self.output_dim == 1:
            return logits.squeeze(-1)  # (B, T)
        return logits  # (B, T, output_dim)


class KimiLinearSingleKDA(KimiLinearKDA):
    """1-Layer Kimi Linear architecture (1 KDA block + SwiGLU MLP) for binary classification."""

    def __init__(
        self,
        vocab_size: int = 512,
        d_model: int = 64,
        num_heads: int = 4,
        mlp_hidden: int = 192,
        conv_kernel: int = 4,
    ):
        super().__init__(
            vocab_size=vocab_size,
            num_layers=1,
            d_model=d_model,
            num_heads=num_heads,
            mlp_hidden=mlp_hidden,
            conv_kernel=conv_kernel,
        )
