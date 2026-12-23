"""
Adapted from https://github.com/lucidrains/rotary-embedding-torch
"""

from math import pi

import torch
from einops import rearrange, repeat
from torch import nn
from torch.amp import autocast


def rotate_half(x):
    x = rearrange(x, "... (d r) -> ... d r", r=2)
    x1, x2 = x.unbind(dim=-1)
    x = torch.stack((-x2, x1), dim=-1)
    return rearrange(x, "... d r -> ... (d r)")


@autocast("cuda", enabled=False)
def apply_rotary_emb(freqs, t):
    dtype = t.dtype
    rot_dim = freqs.shape[-1]
    t_rot, t_pass = t[..., :rot_dim], t[..., rot_dim:]
    t_rot = t_rot * freqs.cos() + rotate_half(t_rot) * freqs.sin()
    return torch.cat((t_rot, t_pass), dim=-1).type(dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim, freqs_for="lang", theta=10000, max_freq=10, cache_max_seq_len=8192):
        super().__init__()
        self.freqs_for = freqs_for
        if freqs_for == "lang":
            freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
        else:
            freqs = torch.linspace(1.0, max_freq / 2, dim // 2) * pi
        self.freqs = nn.Parameter(freqs, requires_grad=False)
        self.cache_max_seq_len = cache_max_seq_len
        self.register_buffer("cached_freqs", torch.zeros(cache_max_seq_len, dim), persistent=False)
        self.register_buffer("cached_freqs_seq_len", torch.tensor(0), persistent=False)

    def rotate_queries_or_keys(self, t):
        seq_len = t.shape[-2]
        seq = torch.arange(seq_len, device=t.device, dtype=t.dtype)
        return apply_rotary_emb(self.forward(seq, seq_len=seq_len), t)

    def get_axial_freqs(self, *dims):
        all_freqs = []
        for ind, dim in enumerate(dims):
            if self.freqs_for == "pixel" and ind >= len(dims) - 2:
                pos = torch.linspace(-1, 1, steps=dim, device=self.freqs.device)
            else:
                pos = torch.arange(dim, device=self.freqs.device)
            all_axis = [None] * len(dims)
            all_axis[ind] = slice(None)
            all_freqs.append(self.forward(pos, seq_len=dim)[(Ellipsis, *all_axis, slice(None))])
        return torch.cat(torch.broadcast_tensors(*all_freqs), dim=-1)

    @autocast("cuda", enabled=False)
    def forward(self, t, seq_len):
        use_cache = self.freqs_for != "pixel" and seq_len <= self.cache_max_seq_len
        if use_cache and seq_len <= self.cached_freqs_seq_len.item():
            return self.cached_freqs[:seq_len].detach()
        freqs = torch.einsum("..., f -> ... f", t.type(self.freqs.dtype), self.freqs)
        freqs = repeat(freqs, "... n -> ... (n r)", r=2)
        if use_cache:
            self.cached_freqs[:seq_len] = freqs.detach()
            self.cached_freqs_seq_len.copy_(seq_len)
        return freqs
