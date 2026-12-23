"""
References:
    - DiT: https://github.com/facebookresearch/DiT/blob/main/models.py
    - Oasis: https://github.com/etched-ai/open-oasis/blob/master/dit.py
"""

import math

import torch
import torch.nn.functional as F
from einops import rearrange
from timm.models.vision_transformer import Mlp
from torch import nn

from ..camera import intrinsics, pose_to_c2w
from .attention import SpatialAxialAttention, TemporalAxialAttention
from .rotary import RotaryEmbedding

ROLES = ("anchor", "complementary", "revisit")
ROLE_IDS = {"target": 0, "anchor": 1, "complementary": 2, "revisit": 3}


def modulate(x, shift, scale):
    fixed_dims = [1] * len(shift.shape[1:])
    shift = shift.repeat(x.shape[0] // shift.shape[0], *fixed_dims)
    scale = scale.repeat(x.shape[0] // scale.shape[0], *fixed_dims)
    while shift.dim() < x.dim():
        shift = shift.unsqueeze(-2)
        scale = scale.unsqueeze(-2)
    return x * (1 + scale) + shift


def gate(x, g):
    fixed_dims = [1] * len(g.shape[1:])
    g = g.repeat(x.shape[0] // g.shape[0], *fixed_dims)
    while g.dim() < x.dim():
        g = g.unsqueeze(-2)
    return g * x


class PatchEmbed(nn.Module):
    def __init__(self, img_height, img_width, patch_size, in_chans, embed_dim, flatten=True):
        super().__init__()
        self.patch_size = patch_size
        self.grid_size = (img_height // patch_size, img_width // patch_size)
        self.flatten = flatten
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)
        return rearrange(x, "B C H W -> B (H W) C" if self.flatten else "B C H W -> B H W C")


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    def forward(self, t):
        return self.mlp(self.timestep_embedding(t, self.frequency_embedding_size))


class FinalLayer(nn.Module):
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size))

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        return self.linear(modulate(self.norm_final(x), shift, scale))


class MemoryAttention(nn.Module):
    """Unified reader: every target token attends to all tokens of the active memory frames.

    Keys carry the memory role and the Plucker rays of each memory view relative to the target camera;
    values stay visual. A per-role logit bias of -log(#valid frames) keeps roles with more slots from
    dominating the softmax.
    """

    def __init__(self, hidden_size, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.to_q = nn.Linear(hidden_size, hidden_size, bias=False)
        self.to_k = nn.Linear(hidden_size, hidden_size, bias=False)
        self.to_v = nn.Linear(hidden_size, hidden_size, bias=False)
        self.key_pose_proj = nn.Linear(6, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.memory_role_embed = nn.Embedding(len(ROLE_IDS), hidden_size)
        nn.init.constant_(self.memory_role_embed.weight, 0)

    def _split_heads(self, x):
        return rearrange(x, "b n (h d) -> b h n d", h=self.num_heads)

    def forward(self, target, memory, memory_rays, memory_roles, memory_mask, role_lengths):
        B, T, H, W, D = target.shape
        M = memory.shape[1]
        if M == 0:
            return target.new_zeros(target.shape)
        P = H * W

        q = self._split_heads(self.to_q(rearrange(target, "b t h w d -> (b t) (h w) d")))
        memory_tokens = rearrange(memory, "b m h w d -> b m (h w) d")
        key_tokens = memory_tokens + self.memory_role_embed(memory_roles)[:, :, None]
        key_cond = self.key_pose_proj(rearrange(memory_rays.to(dtype=target.dtype), "b t m h w r -> b t m (h w) r"))
        k = self.to_k(key_tokens[:, None] + key_cond)
        k = self._split_heads(rearrange(k, "b t m p d -> (b t) (m p) d"))
        v = self._split_heads(self.to_v(rearrange(memory_tokens, "b m p d -> b (m p) d")))

        role_bias = []
        for role_mask in memory_mask.split(role_lengths, dim=1):
            count = role_mask.sum(dim=-1, dtype=torch.float32).clamp_min(1.0)
            role_bias.append((-torch.log(count))[:, None].expand(-1, role_mask.shape[1]))
        frame_bias = torch.cat(role_bias, dim=1)

        key_valid = memory_mask[:, :, None].expand(B, M, P).reshape(B, M * P)
        active = key_valid.any(dim=1)
        key_valid = torch.cat([key_valid, ~active[:, None]], dim=1)
        token_bias = frame_bias[:, :, None].expand(B, M, P).reshape(B, M * P)
        token_bias = torch.cat([token_bias, token_bias.new_zeros((B, 1))], dim=1)

        # A zero dummy key keeps rows without valid memory finite; their output is zeroed below.
        rows = torch.arange(B, device=target.device).repeat_interleave(T)
        k = torch.cat([k, k.new_zeros((B * T, self.num_heads, 1, self.head_dim))], dim=2)
        v = torch.cat([v, v.new_zeros((B, self.num_heads, 1, self.head_dim))], dim=2).index_select(0, rows)
        attn_bias = token_bias[rows, None, None].to(dtype=q.dtype)
        attn_bias = attn_bias.masked_fill(~key_valid[rows][:, None, None], float("-inf"))

        x = F.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous(), attn_mask=attn_bias)
        x = rearrange(x, "n h p d -> n p (h d)")
        x = self.out_proj(x).to(dtype=target.dtype)
        x = rearrange(x, "(b t) (h w) d -> b t h w d", b=B, t=T, h=H, w=W)
        return x * active[:, None, None, None, None].to(dtype=x.dtype)


class SpatioTemporalDiTBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, spatial_rotary_emb, temporal_rotary_emb, mlp_ratio=4.0):
        super().__init__()
        mlp_hidden_dim = int(hidden_size * mlp_ratio)

        def mlp():
            return Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=lambda: nn.GELU(approximate="tanh"), drop=0)

        def adaln():
            return nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size))

        def norm():
            return nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

        self.s_norm1, self.s_norm2 = norm(), norm()
        self.s_attn = SpatialAxialAttention(hidden_size, num_heads, spatial_rotary_emb)
        self.s_mlp = mlp()
        self.s_adaLN_modulation = adaln()

        self.t_norm1, self.t_norm2 = norm(), norm()
        self.t_attn = TemporalAxialAttention(hidden_size, num_heads, temporal_rotary_emb)
        self.t_mlp = mlp()
        self.t_adaLN_modulation = adaln()

        self.r_norm1, self.r_norm2 = norm(), norm()
        self.r_attn_memory = MemoryAttention(hidden_size, num_heads)
        self.r_mlp = mlp()
        self.r_adaLN_modulation = adaln()

    def forward(self, x, c, c_action, n_target, memory_rays, memory_roles, memory_mask, role_lengths, temporal_bias):
        s_shift_msa, s_scale_msa, s_gate_msa, s_shift_mlp, s_scale_mlp, s_gate_mlp = self.s_adaLN_modulation(c).chunk(6, dim=-1)
        x = x + gate(self.s_attn(modulate(self.s_norm1(x), s_shift_msa, s_scale_msa)), s_gate_msa)
        x = x + gate(self.s_mlp(modulate(self.s_norm2(x), s_shift_mlp, s_scale_mlp)), s_gate_mlp)

        t_shift_msa, t_scale_msa, t_gate_msa, t_shift_mlp, t_scale_mlp, t_gate_mlp = self.t_adaLN_modulation(c_action).chunk(6, dim=-1)
        x = x + gate(self.t_attn(modulate(self.t_norm1(x), t_shift_msa, t_scale_msa), temporal_bias), t_gate_msa)
        x = x + gate(self.t_mlp(modulate(self.t_norm2(x), t_shift_mlp, t_scale_mlp)), t_gate_mlp)

        r_shift_msa, r_scale_msa, r_gate_msa, r_shift_mlp, r_scale_mlp, r_gate_mlp = self.r_adaLN_modulation(c).chunk(6, dim=-1)
        h = modulate(self.r_norm1(x), r_shift_msa, r_scale_msa)
        delta = self.r_attn_memory(h[:, :n_target], h[:, n_target:], memory_rays, memory_roles, memory_mask, role_lengths)
        x = torch.cat([x[:, :n_target] + gate(delta, r_gate_msa[:, :n_target]), x[:, n_target:]], dim=1)
        return x + gate(self.r_mlp(modulate(self.r_norm2(x), r_shift_mlp, r_scale_mlp)), r_gate_mlp)


class DiT(nn.Module):
    """Oasis spatio-temporal DiT with a memory block in every layer.

    The packed sequence is [target window][anchor][complementary][revisit]. Target frames attend causally
    to each other, memory frames only to themselves; memory reaches the targets through the memory block.
    """

    def __init__(
        self,
        image_hw,
        vertical_fov,
        input_h=18,
        input_w=32,
        patch_size=2,
        in_channels=16,
        hidden_size=1024,
        depth=16,
        num_heads=16,
        mlp_ratio=4.0,
        action_dim=25,
    ):
        super().__init__()
        self.image_hw = tuple(image_hw)
        self.vertical_fov = vertical_fov
        self.out_channels = in_channels
        self.x_embedder = PatchEmbed(input_h, input_w, patch_size, in_channels, hidden_size, flatten=False)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.spatial_rotary_emb = RotaryEmbedding(dim=hidden_size // num_heads // 2, freqs_for="pixel", max_freq=256)
        self.temporal_rotary_emb = RotaryEmbedding(dim=hidden_size // num_heads)
        self.external_cond = nn.Linear(action_dim, hidden_size)
        self.blocks = nn.ModuleList(
            [
                SpatioTemporalDiTBlock(hidden_size, num_heads, self.spatial_rotary_emb, self.temporal_rotary_emb, mlp_ratio)
                for _ in range(depth)
            ]
        )
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)
        self.initialize_weights()

    def initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        for block in self.blocks:
            for adaln in (block.s_adaLN_modulation, block.t_adaLN_modulation):
                nn.init.constant_(adaln[-1].weight, 0)
                nn.init.constant_(adaln[-1].bias, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def zero_memory_gates(self):
        """Make every memory block an identity map, e.g. after loading a memory-free checkpoint."""
        with torch.no_grad():
            for block in self.blocks:
                for param in block.r_adaLN_modulation[-1].parameters():
                    chunk = param.shape[0] // 6
                    param[2 * chunk : 3 * chunk].zero_()
                    param[5 * chunk : 6 * chunk].zero_()

    def unpatchify(self, x):
        p = self.x_embedder.patch_size
        h, w = x.shape[1], x.shape[2]
        x = x.reshape(shape=(x.shape[0], h, w, p, p, self.out_channels))
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(shape=(x.shape[0], self.out_channels, h * p, w * p))

    def memory_rays(self, poses, n_target, role_lengths, grid_h, grid_w):
        """Plucker rays [B, T, M, h, w, 6] of every memory view in the camera frame of every target.

        Rays are computed role by role: the matmuls may run in TF32, so the batching is part of the numerics.
        """
        B = poses.shape[0]
        with torch.autocast(device_type=poses.device.type, enabled=False):
            poses = poses.to(dtype=torch.float32)
            image_hw = torch.tensor(self.image_hw, device=poses.device, dtype=torch.float32).expand(B, 2)
            image_h, image_w = image_hw[:, 0].view(B, 1, 1), image_hw[:, 1].view(B, 1, 1)
            y = (torch.arange(grid_h, device=poses.device, dtype=torch.float32).view(1, grid_h, 1) + 0.5) * (image_h / grid_h)
            x = (torch.arange(grid_w, device=poses.device, dtype=torch.float32).view(1, 1, grid_w) + 0.5) * (image_w / grid_w)
            fx, fy, cx, cy = (value.view(B, 1, 1) for value in intrinsics(image_hw, self.vertical_fov).unbind(dim=-1))
            directions = torch.stack(
                (
                    (-(x - cx) / fx).expand(-1, grid_h, -1),
                    (-(y - cy) / fy).expand(-1, -1, grid_w),
                    torch.ones((B, grid_h, grid_w), device=poses.device, dtype=torch.float32),
                ),
                dim=-1,
            )
            directions = F.normalize(directions, dim=-1)

            c2w = pose_to_c2w(poses)
            target_rot = c2w[:, :n_target, :3, :3].transpose(-1, -2)
            target_t = c2w[:, :n_target, :3, 3]
            target_w2c = torch.eye(4, device=poses.device, dtype=torch.float32).view(1, 1, 4, 4).repeat(B, n_target, 1, 1)
            target_w2c[:, :, :3, :3] = target_rot
            target_w2c[:, :, :3, 3] = -torch.matmul(target_rot, target_t.unsqueeze(-1)).squeeze(-1)

            rays, start = [], n_target
            for length in role_lengths:
                relative_c2w = torch.matmul(target_w2c[:, :, None], c2w[:, None, start : start + length])
                rays_d = F.normalize(torch.einsum("bhwj,btmij->btmhwi", directions, relative_c2w[..., :3, :3]), dim=-1)
                rays_o = relative_c2w[..., :3, 3][:, :, :, None, None, :].expand(-1, -1, -1, grid_h, grid_w, -1)
                rays.append(torch.cat([torch.linalg.cross(rays_o, rays_d, dim=-1), rays_d], dim=-1))
                start += length
            return torch.cat(rays, dim=2)

    def temporal_bias(self, memory_mask, n_target, B, H, W, dtype, device):
        T = n_target + memory_mask.shape[1]
        allow = torch.zeros((B, T, T), dtype=torch.bool, device=device)
        target_idx = torch.arange(n_target, device=device)
        allow[:, :n_target, :n_target] = target_idx[:, None] >= target_idx[None, :]
        valid = torch.cat([torch.ones((B, n_target), dtype=torch.bool, device=device), memory_mask], dim=1)
        allow = allow & valid[:, :, None] & valid[:, None, :]
        diag = torch.arange(T, device=device)
        allow[:, diag, diag] = True
        bias = torch.zeros((B, T, T), dtype=dtype, device=device).masked_fill(~allow, float("-inf"))
        return bias.repeat_interleave(H * W, dim=0)[:, None]

    def forward(self, x, t, actions, poses, memory_roles, memory_mask, role_lengths):
        """
        x: [B, T + M, C, H, W] packed latents, t: [B, T + M] timesteps, actions: [B, T + M, A],
        poses: [B, T + M, 5], memory_roles: [B, M], memory_mask: [B, M], role_lengths: memory slots per role.
        """
        B, T_all = x.shape[:2]
        n_target = T_all - memory_roles.shape[1]
        x = rearrange(self.x_embedder(rearrange(x, "b t c h w -> (b t) c h w")), "(b t) h w d -> b t h w d", t=T_all)
        c = rearrange(self.t_embedder(rearrange(t, "b t -> (b t)")), "(b t) d -> b t d", t=T_all)
        c_action = c + self.external_cond(actions)
        _, _, grid_h, grid_w, _ = x.shape
        memory_rays = self.memory_rays(poses, n_target, role_lengths, grid_h, grid_w).to(dtype=x.dtype)
        temporal_bias = self.temporal_bias(memory_mask, n_target, B, grid_h, grid_w, x.dtype, x.device)
        for block in self.blocks:
            x = block(x, c, c_action, n_target, memory_rays, memory_roles, memory_mask, role_lengths, temporal_bias)
        x = self.final_layer(x[:, :n_target], c[:, :n_target])
        x = self.unpatchify(rearrange(x, "b t h w d -> (b t) h w d"))
        return rearrange(x, "(b t) c h w -> b t c h w", t=n_target)
