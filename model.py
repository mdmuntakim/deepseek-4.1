"""Compact DeepSeek-V4.1-inspired architecture in PyTorch.

Features:
- Multi-Head Latent Attention (MLA) with low-rank KV/Q compression & decoupled RoPE
- Sparse Mixture-of-Experts (MoE) with top-k routing, shared SwiGLU expert & aux load-balance loss
- Compact Engram n-gram hash lookup table gated into the residual stream
- RMSNorm and tied embeddings
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DeepSeekV41Config:
    vocab_size: int = 260
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 8
    kv_lora_rank: int = 64
    q_lora_rank: int = 64
    qk_nope_dim: int = 16
    qk_rope_dim: int = 16
    v_head_dim: int = 32
    num_experts: int = 8
    top_k: int = 2
    moe_hidden: int = 256
    shared_hidden: int = 256
    engram_buckets: int = 4096
    engram_dim: int = 64
    max_seq_len: int = 256
    rope_theta: float = 10000.0
    rms_eps: float = 1e-6
    aux_loss_weight: float = 0.01

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> "DeepSeekV41Config":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


def precompute_rope(dim: int, max_seq_len: int, theta: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    half = dim // 2
    freqs = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) * 2.0 / dim))
    pos = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(pos, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D), cos/sin: (T, D/2)
    t = x.shape[2]
    c = cos[:t].unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin[:t].unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out = torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
    return out.flatten(-2)


class MultiHeadLatentAttention(nn.Module):
    """Low-rank KV & Q compression (MLA) with decoupled RoPE."""

    def __init__(self, cfg: DeepSeekV41Config):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.qk_nope_dim = cfg.qk_nope_dim
        self.qk_rope_dim = cfg.qk_rope_dim
        self.v_head_dim = cfg.v_head_dim
        self.kv_lora_rank = cfg.kv_lora_rank

        # Query low-rank path
        self.w_dq = nn.Linear(cfg.d_model, cfg.q_lora_rank, bias=False)
        self.q_norm = RMSNorm(cfg.q_lora_rank, cfg.rms_eps)
        self.w_uq = nn.Linear(cfg.q_lora_rank, cfg.n_heads * (cfg.qk_nope_dim + cfg.qk_rope_dim), bias=False)

        # KV low-rank latent path + decoupled key RoPE
        self.w_dkv = nn.Linear(cfg.d_model, cfg.kv_lora_rank + cfg.qk_rope_dim, bias=False)
        self.kv_norm = RMSNorm(cfg.kv_lora_rank, cfg.rms_eps)
        self.w_ukv = nn.Linear(cfg.kv_lora_rank, cfg.n_heads * (cfg.qk_nope_dim + cfg.v_head_dim), bias=False)

        self.w_o = nn.Linear(cfg.n_heads * cfg.v_head_dim, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape

        # Queries
        c_q = self.q_norm(self.w_dq(x))
        q = self.w_uq(c_q).view(bsz, seqlen, self.n_heads, self.qk_nope_dim + self.qk_rope_dim)
        q_nope, q_rope = q.split([self.qk_nope_dim, self.qk_rope_dim], dim=-1)
        q_rope = apply_rope(q_rope.transpose(1, 2), cos, sin)
        q_all = torch.cat([q_nope.transpose(1, 2), q_rope], dim=-1)

        # Compressed KV + shared decoupled k_rope
        kv_raw = self.w_dkv(x)
        c_kv, k_rope = kv_raw.split([self.kv_lora_rank, self.qk_rope_dim], dim=-1)
        c_kv = self.kv_norm(c_kv)
        kv_up = self.w_ukv(c_kv).view(bsz, seqlen, self.n_heads, self.qk_nope_dim + self.v_head_dim)
        k_nope, v = kv_up.split([self.qk_nope_dim, self.v_head_dim], dim=-1)
        k_rope = apply_rope(k_rope.unsqueeze(2).expand(bsz, seqlen, self.n_heads, self.qk_rope_dim).transpose(1, 2), cos, sin)
        k_all = torch.cat([k_nope.transpose(1, 2), k_rope], dim=-1)
        v_all = v.transpose(1, 2)

        attn = F.scaled_dot_product_attention(q_all, k_all, v_all, is_causal=True)
        out = attn.transpose(1, 2).contiguous().view(bsz, seqlen, self.n_heads * self.v_head_dim)
        return self.w_o(out)


class SwiGLUExpert(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class SparseMoE(nn.Module):
    """Top-k sparse Mixture-of-Experts with 1 shared always-active expert."""

    def __init__(self, cfg: DeepSeekV41Config):
        super().__init__()
        self.num_experts = cfg.num_experts
        self.top_k = cfg.top_k
        self.router = nn.Linear(cfg.d_model, cfg.num_experts, bias=False)
        self.shared_expert = SwiGLUExpert(cfg.d_model, cfg.shared_hidden)
        self.experts = nn.ModuleList([SwiGLUExpert(cfg.d_model, cfg.moe_hidden) for _ in range(cfg.num_experts)])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seqlen, d = x.shape
        flat_x = x.view(-1, d)
        logits = self.router(flat_x)
        probs = F.softmax(logits.float(), dim=-1)

        topk_w, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        # Load-balancing auxiliary loss
        one_hot = F.one_hot(topk_idx, num_classes=self.num_experts).float()
        freq = one_hot.mean(dim=(0, 1))
        mean_prob = probs.mean(dim=0)
        aux_loss = self.num_experts * torch.sum(freq * mean_prob)

        # Sparse expert dispatch
        out = self.shared_expert(flat_x)
        for e_id, expert in enumerate(self.experts):
            mask = topk_idx == e_id
            if not mask.any():
                continue
            token_idx, slot_idx = mask.nonzero(as_tuple=True)
            weights = topk_w[token_idx, slot_idx].unsqueeze(-1).to(flat_x.dtype)
            out.index_add_(0, token_idx, expert(flat_x[token_idx]) * weights)

        return out.view(bsz, seqlen, d), aux_loss


class EngramLookup(nn.Module):
    """Compact n-gram hash lookup table gated into the residual stream."""

    def __init__(self, cfg: DeepSeekV41Config):
        super().__init__()
        self.buckets = cfg.engram_buckets
        self.table = nn.Embedding(cfg.engram_buckets, cfg.engram_dim)
        self.proj = nn.Linear(cfg.engram_dim, cfg.d_model, bias=False)
        self.gate = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, input_ids: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        prev1 = torch.roll(input_ids, shifts=1, dims=1)
        prev1[:, 0] = 0
        prev2 = torch.roll(input_ids, shifts=2, dims=1)
        prev2[:, :2] = 0
        ngram_hash = (input_ids * 1315423911 + prev1 * 2654435761 + prev2 * 40503) % self.buckets
        emb = self.proj(self.table(ngram_hash))
        g = torch.sigmoid(self.gate(h))
        return g * emb


class DeepSeekV41Block(nn.Module):
    def __init__(self, cfg: DeepSeekV41Config):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.attn = MultiHeadLatentAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.moe = SparseMoE(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        moe_out, aux_loss = self.moe(self.ffn_norm(x))
        x = x + moe_out
        return x, aux_loss


class DeepSeekV41LM(nn.Module):
    def __init__(self, cfg: DeepSeekV41Config):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.engram = EngramLookup(cfg)
        self.blocks = nn.ModuleList([DeepSeekV41Block(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # tied embeddings

        cos, sin = precompute_rope(cfg.qk_rope_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        x = self.tok_emb(input_ids)
        x = x + self.engram(input_ids, x)
        total_aux = torch.tensor(0.0, device=x.device, dtype=x.dtype)
        for blk in self.blocks:
            x, aux = blk(x, self.rope_cos, self.rope_sin)
            total_aux = total_aux + aux
        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None
        if labels is not None:
            ce = F.cross_entropy(logits[:, :-1, :].reshape(-1, self.cfg.vocab_size), labels[:, 1:].reshape(-1), ignore_index=-100)
            loss = ce + self.cfg.aux_loss_weight * (total_aux / len(self.blocks))
        return logits, loss, total_aux
