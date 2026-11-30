"""1-Layer Kimi Linear (Kimi Delta Attention) model for next-token punctuation classification."""

from contextlib import nullcontext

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
        x_fp32 = x.float()
        norm = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        out = x_fp32 * torch.rsqrt(norm + self.eps) * self.weight.float()
        return out.to(x.dtype)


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

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        conv_kernel: int = 4,
        chunk_size: int = 16,
    ):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.chunk_size = chunk_size
        self.profile_stages = False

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

    def _forward_recurrent(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _, _ = q.shape
        state = q.new_zeros(bsz, self.num_heads, self.head_dim, self.head_dim)
        alpha_u = alpha.unsqueeze(-1)  # (B, T, H, d_k, 1)
        beta_u = beta.unsqueeze(-1)    # (B, T, H, 1)
        outputs = []

        for t in range(seq_len):
            q_t = q[:, t].unsqueeze(-2)    # (B, H, 1, d_k)
            k_t = k[:, t]                  # (B, H, d_k)
            v_t = v[:, t]                  # (B, H, d_v)

            decayed_state = state * alpha_u[:, t]
            retrieved = torch.matmul(k_t.unsqueeze(-2), decayed_state).squeeze(-2)
            delta = (v_t - retrieved) * beta_u[:, t]
            state = decayed_state + torch.matmul(k_t.unsqueeze(-1), delta.unsqueeze(-2))
            outputs.append(torch.matmul(q_t, state).squeeze(-2))

        return torch.stack(outputs, dim=1)  # (B, T, H, d_k)

    def _stage(self, name: str):
        if self.profile_stages:
            return torch.profiler.record_function(name)
        return nullcontext()

    def _forward_chunkwise(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        gamma: torch.Tensor,
        beta: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, num_heads, head_dim = q.shape
        chunk_size = self.chunk_size
        pad_len = (chunk_size - (seq_len % chunk_size)) % chunk_size

        if pad_len > 0:
            q = F.pad(q, (0, 0, 0, 0, 0, pad_len))
            k = F.pad(k, (0, 0, 0, 0, 0, pad_len))
            v = F.pad(v, (0, 0, 0, 0, 0, pad_len))
            gamma = F.pad(gamma, (0, 0, 0, 0, 0, pad_len))
            beta = F.pad(beta, (0, 0, 0, pad_len))

        padded_len = seq_len + pad_len
        num_chunks = padded_len // chunk_size

        # Reshape to (B, H, num_chunks, chunk_size, d)
        q_c = q.view(bsz, num_chunks, chunk_size, num_heads, head_dim).permute(0, 3, 1, 2, 4)
        k_c = k.view(bsz, num_chunks, chunk_size, num_heads, head_dim).permute(0, 3, 1, 2, 4)
        v_c = v.view(bsz, num_chunks, chunk_size, num_heads, head_dim).permute(0, 3, 1, 2, 4)
        gamma_c = gamma.view(bsz, num_chunks, chunk_size, num_heads, head_dim).permute(0, 3, 1, 2, 4).float()
        beta_c = beta.view(bsz, num_chunks, chunk_size, num_heads).permute(0, 3, 1, 2)

        with self._stage("kda/decay_mat"):
            # Cumulative log-decay within each chunk, factored around chunk midpoint
            # to avoid materializing a 6D (B, H, N, C, C, d_k) tensor.
            g_cum = torch.cumsum(gamma_c, dim=3)  # (B, H, N, C, d_k)
            g_ref = g_cum[:, :, :, chunk_size // 2 : chunk_size // 2 + 1, :]
            scale_pos = torch.exp((g_cum - g_ref).clamp(-12.0, 12.0))
            scale_neg = torch.exp((g_ref - g_cum).clamp(-12.0, 12.0))

            q_scaled = q_c.float() * scale_pos
            k_scaled_pos = k_c.float() * scale_pos
            k_scaled_neg = k_c.float() * scale_neg

            causal_mask = torch.tril(
                torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device)
            )
            strict_mask = torch.tril(causal_mask, diagonal=-1)

            attn_qk = torch.matmul(q_scaled, k_scaled_neg.transpose(-1, -2)).masked_fill(
                ~causal_mask, 0.0
            )
            m_raw = torch.matmul(k_scaled_pos, k_scaled_neg.transpose(-1, -2)).masked_fill(
                ~strict_mask, 0.0
            )
            m_mat = m_raw * beta_c.float().unsqueeze(-1)

        with self._stage("kda/solve_triangular"):
            eye = torch.eye(chunk_size, dtype=torch.float32, device=q.device)
            lower_tri = eye + m_mat

            decay_start = torch.exp(g_cum)
            q_tilde = q_c.float() * decay_start
            k_tilde = k_c.float() * decay_start

            rhs_v = beta_c.float().unsqueeze(-1) * v_c.float()
            rhs_k = beta_c.float().unsqueeze(-1) * k_tilde
            rhs_both = torch.cat([rhs_v, rhs_k], dim=-1)
            sol_both = torch.linalg.solve_triangular(lower_tri, rhs_both, upper=False, unitriangular=True)
            u_c = sol_both[..., :head_dim]
            w_c = sol_both[..., head_dim:]

            g_end = g_cum[:, :, :, -1:, :]
            decay_end = torch.exp(g_end).squeeze(3).unsqueeze(-1)  # (B, H, N, d_k, 1)
            k_hat = k_c.float() * torch.exp(g_end - g_cum)

        with self._stage("kda/chunk_loop"):
            state = q.new_zeros(bsz, num_heads, head_dim, head_dim, dtype=torch.float32)
            u_list = u_c.unbind(dim=2)
            w_list = w_c.unbind(dim=2)
            q_tilde_list = q_tilde.unbind(dim=2)
            attn_list = attn_qk.unbind(dim=2)
            decay_end_list = decay_end.unbind(dim=2)
            k_hat_t_list = k_hat.transpose(-1, -2).unbind(dim=2)

            out_chunks = []
            for c in range(num_chunks):
                delta_c = u_list[c] - torch.matmul(w_list[c], state)
                o_c = torch.matmul(q_tilde_list[c], state) + torch.matmul(attn_list[c], delta_c)
                state = state * decay_end_list[c] + torch.matmul(k_hat_t_list[c], delta_c)
                out_chunks.append(o_c)

            out = (
                torch.stack(out_chunks, dim=2)
                .reshape(bsz, num_heads, padded_len, head_dim)[:, :, :seq_len, :]
                .to(q.dtype)
            )
            return out.permute(0, 2, 1, 3)  # (B, T, H, d_v)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        with self._stage("kda/proj_conv"):
            q = self.q_conv(self.q_proj(x)).view(bsz, seq_len, self.num_heads, self.head_dim)
            k = self.k_conv(self.k_proj(x)).view(bsz, seq_len, self.num_heads, self.head_dim)
            v = self.v_conv(self.v_proj(x)).view(bsz, seq_len, self.num_heads, self.head_dim)

            # L2-normalize q and k per head in float32 for delta-rule & FP16 AMP stability
            q = F.normalize(q.float(), p=2.0, dim=-1, eps=1e-6)
            k = F.normalize(k.float(), p=2.0, dim=-1, eps=1e-6)

            # Channel-wise log-decay gamma_t = log(alpha_t) and scalar update strength beta_t
            alpha_logits = self.alpha_proj(x).float()
            beta = torch.sigmoid(self.beta_proj(x).float())
            g = torch.sigmoid(self.g_proj(x).float()).view(
                bsz, seq_len, self.num_heads, self.head_dim
            )

        if self.chunk_size > 1:
            gamma = F.logsigmoid(alpha_logits).view(
                bsz, seq_len, self.num_heads, self.head_dim
            )
            # Run the chunked delta-rule in fp32. Under AMP, torch.matmul would be
            # autocast to fp16, and scale_neg can reach exp(12) ~ 1.6e5, so the
            # products overflow fp16 (max 65504) and produce inf/NaN.
            with torch.autocast(device_type="cuda", enabled=False):
                out = self._forward_chunkwise(q, k, v, gamma, beta)
        else:
            alpha = torch.sigmoid(alpha_logits).view(
                bsz, seq_len, self.num_heads, self.head_dim
            )
            out = self._forward_recurrent(q, k, v.float(), alpha, beta)

        with self._stage("kda/out_norm_proj"):
            out = self.o_norm(out) * g
            out = out.reshape(bsz, seq_len, self.d_model).to(x.dtype)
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
        chunk_size: int = 16,
    ):
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.kda = KimiDeltaAttention(
            d_model=d_model,
            num_heads=num_heads,
            conv_kernel=conv_kernel,
            chunk_size=chunk_size,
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
        chunk_size: int = 16,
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
        self.chunk_size = chunk_size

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
                    chunk_size=chunk_size,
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
