"""
References:
    - Oasis: https://github.com/etched-ai/open-oasis/blob/master/vae.py
    - MAE: https://github.com/facebookresearch/mae
"""

import functools

import torch.nn.functional as F
from einops import rearrange
from timm.models.vision_transformer import Mlp
from torch import nn

from .dit import PatchEmbed
from .rotary import RotaryEmbedding, apply_rotary_emb

SCALING_FACTOR = 0.07843137255


class Attention(nn.Module):
    def __init__(self, dim, num_heads, frame_height, frame_width, qkv_bias=False):
        super().__init__()
        self.num_heads = num_heads
        self.frame_height = frame_height
        self.frame_width = frame_width
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        rotary_freqs = RotaryEmbedding(
            dim=dim // num_heads // 4, freqs_for="pixel", max_freq=frame_height * frame_width
        ).get_axial_freqs(frame_height, frame_width)
        self.register_buffer("rotary_freqs", rotary_freqs, persistent=False)

    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = (
            rearrange(t, "b (H W) (h d) -> b h H W d", H=self.frame_height, W=self.frame_width, h=self.num_heads)
            for t in (q, k, v)
        )
        q = apply_rotary_emb(self.rotary_freqs, q)
        k = apply_rotary_emb(self.rotary_freqs, k)
        q, k, v = (rearrange(t, "b h H W d -> b h (H W) d") for t in (q, k, v))
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(rearrange(x, "b h N d -> b N (h d)"))


class AttentionBlock(nn.Module):
    def __init__(self, dim, num_heads, frame_height, frame_width, mlp_ratio, norm_layer):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads, frame_height, frame_width, qkv_bias=True)
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=nn.GELU)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class AutoencoderKL(nn.Module):
    """ViT-L/20 frame autoencoder of Oasis: a 360x640 frame <-> 18x32 tokens of 16 channels."""

    def __init__(
        self,
        latent_dim=16,
        input_height=360,
        input_width=640,
        patch_size=20,
        enc_dim=1024,
        enc_depth=6,
        enc_heads=16,
        dec_dim=1024,
        dec_depth=12,
        dec_heads=16,
        mlp_ratio=4.0,
    ):
        super().__init__()
        norm_layer = functools.partial(nn.LayerNorm, eps=1e-6)
        self.input_height = input_height
        self.input_width = input_width
        self.patch_size = patch_size
        self.seq_h = input_height // patch_size
        self.seq_w = input_width // patch_size
        self.patch_dim = 3 * patch_size**2
        self.patch_embed = PatchEmbed(input_height, input_width, patch_size, 3, enc_dim)
        self.encoder = nn.ModuleList(
            [AttentionBlock(enc_dim, enc_heads, self.seq_h, self.seq_w, mlp_ratio, norm_layer) for _ in range(enc_depth)]
        )
        self.enc_norm = norm_layer(enc_dim)
        self.quant_conv = nn.Linear(enc_dim, 2 * latent_dim)
        self.post_quant_conv = nn.Linear(latent_dim, dec_dim)
        self.decoder = nn.ModuleList(
            [AttentionBlock(dec_dim, dec_heads, self.seq_h, self.seq_w, mlp_ratio, norm_layer) for _ in range(dec_depth)]
        )
        self.dec_norm = norm_layer(dec_dim)
        self.predictor = nn.Linear(dec_dim, self.patch_dim)

    def unpatchify(self, x):
        bsz = x.shape[0]
        x = x.reshape(bsz, self.seq_h, self.seq_w, self.patch_dim).permute([0, 3, 1, 2])
        x = x.reshape(bsz, 3, self.patch_size, self.patch_size, self.seq_h, self.seq_w).permute([0, 1, 4, 2, 5, 3])
        return x.reshape(bsz, 3, self.input_height, self.input_width)

    def encode(self, x):
        """Posterior mean [B, h*w, C] of frames in [-1, 1]."""
        x = self.patch_embed(x)
        for block in self.encoder:
            x = block(x)
        return self.quant_conv(self.enc_norm(x)).chunk(2, dim=2)[0]

    def decode(self, z):
        z = self.post_quant_conv(z)
        for block in self.decoder:
            z = block(z)
        return self.unpatchify(self.predictor(self.dec_norm(z)))
