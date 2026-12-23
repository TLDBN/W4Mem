"""
Adapted from https://github.com/buoyancy99/diffusion-forcing/blob/main/algorithms/diffusion_forcing/models/attention.py
"""

import torch.nn.functional as F
from einops import rearrange
from torch import nn

from .rotary import apply_rotary_emb


class TemporalAxialAttention(nn.Module):
    def __init__(self, dim, heads, rotary_emb):
        super().__init__()
        self.heads = heads
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Linear(dim, dim)
        self.rotary_emb = rotary_emb

    def forward(self, x, attn_bias):
        B, T, H, W, D = x.shape
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q = rearrange(q, "B T H W (h d) -> (B H W) h T d", h=self.heads)
        k = rearrange(k, "B T H W (h d) -> (B H W) h T d", h=self.heads)
        v = rearrange(v, "B T H W (h d) -> (B H W) h T d", h=self.heads)
        q = self.rotary_emb.rotate_queries_or_keys(q)
        k = self.rotary_emb.rotate_queries_or_keys(k)
        x = F.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous(), attn_mask=attn_bias)
        x = rearrange(x, "(B H W) h T d -> B T H W (h d)", B=B, H=H, W=W)
        return self.to_out(x)


class SpatialAxialAttention(nn.Module):
    def __init__(self, dim, heads, rotary_emb):
        super().__init__()
        self.heads = heads
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Linear(dim, dim)
        self.rotary_emb = rotary_emb

    def forward(self, x):
        B, T, H, W, D = x.shape
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q = rearrange(q, "B T H W (h d) -> (B T) h H W d", h=self.heads)
        k = rearrange(k, "B T H W (h d) -> (B T) h H W d", h=self.heads)
        v = rearrange(v, "B T H W (h d) -> (B T) h H W d", h=self.heads)
        freqs = self.rotary_emb.get_axial_freqs(H, W)
        q = apply_rotary_emb(freqs, q)
        k = apply_rotary_emb(freqs, k)
        q = rearrange(q, "(B T) h H W d -> (B T) h (H W) d", B=B, T=T)
        k = rearrange(k, "(B T) h H W d -> (B T) h (H W) d", B=B, T=T)
        v = rearrange(v, "(B T) h H W d -> (B T) h (H W) d", B=B, T=T)
        x = F.scaled_dot_product_attention(q, k, v)
        x = rearrange(x, "(B T) h (H W) d -> B T H W (h d)", B=B, H=H, W=W)
        return self.to_out(x)
