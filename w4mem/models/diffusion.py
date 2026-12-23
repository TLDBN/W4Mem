"""
Adapted from https://github.com/buoyancy99/diffusion-forcing/blob/main/algorithms/diffusion_forcing/models/diffusion.py
"""

import torch
import torch.nn.functional as F
from torch import nn

from .dit import DiT


def sigmoid_beta_schedule(timesteps, start=-3, end=3, tau=1):
    t = torch.linspace(0, timesteps, timesteps + 1, dtype=torch.float64) / timesteps
    v_start = torch.tensor(start / tau).sigmoid()
    v_end = torch.tensor(end / tau).sigmoid()
    alphas_cumprod = (-((t * (end - start) + start) / tau).sigmoid() + v_end) / (v_end - v_start)
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.999)


def extract(a, t, x_shape):
    return a[t].reshape(*t.shape, *((1,) * (len(x_shape) - 2)))


class Diffusion(nn.Module):
    """v-prediction diffusion over packed [T + M, B, C, H, W] latents; only the first T frames are denoised."""

    def __init__(self, cfg):
        super().__init__()
        self.timesteps = cfg.timesteps
        self.sampling_timesteps = cfg.sampling_timesteps
        self.stabilization_level = cfg.stabilization_level
        self.clip_noise = cfg.clip_noise
        self.snr_clip = cfg.snr_clip
        self.cum_snr_decay = cfg.cum_snr_decay
        self.model = DiT(image_hw=cfg.image_hw, vertical_fov=cfg.vertical_fov)

        alphas_cumprod = torch.cumprod(1.0 - sigmoid_beta_schedule(self.timesteps), dim=0)
        logsnr = torch.log(alphas_cumprod.to(torch.float32)) - torch.log1p(-alphas_cumprod.to(torch.float32))
        snr = alphas_cumprod / (1 - alphas_cumprod)
        buffers = {
            "alphas_cumprod": alphas_cumprod,
            "sqrt_alphas_cumprod": torch.sqrt(alphas_cumprod),
            "sqrt_one_minus_alphas_cumprod": torch.sqrt(1.0 - alphas_cumprod),
            "sqrt_recip_alphas_cumprod": torch.sqrt(1.0 / alphas_cumprod),
            "sqrt_recipm1_alphas_cumprod": torch.sqrt(1.0 / alphas_cumprod - 1),
            "snr": snr,
            "clipped_snr": snr.clamp(max=self.snr_clip),
            "ascending_logsnr": logsnr.flip(0),
        }
        for name, value in buffers.items():
            self.register_buffer(name, value.to(torch.float32).contiguous(), persistent=False)

    def logsnr_to_timestep(self, logsnr):
        """Nearest timestep for each log-SNR; ties go to the cleaner timestep."""
        values = logsnr.to(dtype=torch.float32)
        count = self.ascending_logsnr.shape[0]
        insertion = torch.searchsorted(self.ascending_logsnr, values)
        cleaner = insertion.clamp(max=count - 1)
        noisier = (insertion - 1).clamp(min=0, max=count - 1)
        closer_to_cleaner = (self.ascending_logsnr[cleaner] - values).abs() <= (values - self.ascending_logsnr[noisier]).abs()
        return count - 1 - torch.where(closer_to_cleaner, cleaner, noisier)

    def q_sample(self, x_start, t, noise):
        return extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start + extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise

    def predict_start_from_v(self, x_t, t, v):
        return extract(self.sqrt_alphas_cumprod, t, x_t.shape) * x_t - extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape) * v

    def predict_noise_from_start(self, x_t, t, x0):
        return (extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - x0) / extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)

    def predict_v(self, x_start, t, noise):
        return extract(self.sqrt_alphas_cumprod, t, x_start.shape) * noise - extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * x_start

    def model_predictions(self, x, t, actions, poses, memory_roles, memory_mask, role_lengths):
        n_target = x.shape[0] - memory_roles.shape[0]
        v = self.model(
            x.permute(1, 0, 2, 3, 4),
            t.permute(1, 0),
            actions.permute(1, 0, 2),
            poses.permute(1, 0, 2),
            memory_roles.permute(1, 0),
            memory_mask,
            role_lengths,
        ).permute(1, 0, 2, 3, 4)
        x_start = self.predict_start_from_v(x[:n_target], t[:n_target], v)
        return self.predict_noise_from_start(x[:n_target], t[:n_target], x_start), x_start, v

    def loss_weights(self, t):
        """Min-SNR weights fused causally along the target window."""
        normalized_clipped_snr = self.clipped_snr[t] / self.snr_clip
        normalized_snr = self.snr[t] / self.snr_clip
        cum_snr = torch.zeros_like(normalized_snr)
        for i in range(t.shape[0]):
            if i == 0:
                cum_snr[i] = normalized_clipped_snr[i]
            else:
                cum_snr[i] = self.cum_snr_decay * cum_snr[i - 1] + (1 - self.cum_snr_decay) * normalized_clipped_snr[i]
        cum_snr = F.pad(cum_snr[:-1], (0, 0, 1, 0), value=0.0)
        clipped_fused_snr = 1 - (1 - cum_snr * self.cum_snr_decay) * (1 - normalized_clipped_snr)
        fused_snr = 1 - (1 - cum_snr * self.cum_snr_decay) * (1 - normalized_snr)
        return clipped_fused_snr * self.snr_clip / (fused_snr * self.snr_clip + 1)

    def forward(self, x, actions, noise_levels, poses, memory_roles, memory_mask, role_lengths, stable_mask):
        """Per-element training loss of the targets. Stable memory enters clean at the stabilization level."""
        n_target = x.shape[0] - memory_roles.shape[0]
        stable = torch.zeros_like(noise_levels, dtype=torch.bool)
        stable[n_target:] = stable_mask
        levels = torch.where(stable, torch.full_like(noise_levels, self.stabilization_level - 1), noise_levels)
        noise = torch.clamp(torch.randn_like(x), -self.clip_noise, self.clip_noise)
        noise = torch.where(stable[..., None, None, None], torch.zeros_like(noise), noise)
        noised = self.q_sample(x, levels, noise)
        _, _, v = self.model_predictions(noised, levels, actions, poses, memory_roles, memory_mask, role_lengths)
        target = self.predict_v(x[:n_target], noise_levels[:n_target], noise[:n_target])
        loss = F.mse_loss(v, target.detach(), reduction="none")
        weights = self.loss_weights(noise_levels[:n_target])
        return loss * weights.view(*weights.shape, 1, 1, 1)

    def sample_step(self, x, actions, curr_level, next_level, poses, memory_roles, memory_mask, role_lengths):
        """One deterministic DDIM step. Levels index the sampling schedule; level 0 means clean (stabilized) input."""
        real_steps = torch.linspace(-1, self.timesteps - 1, steps=self.sampling_timesteps + 1, device=x.device).long()
        curr_level = real_steps[curr_level]
        next_level = real_steps[next_level]
        n_target = x.shape[0] - memory_roles.shape[0]

        clipped = torch.where(curr_level < 0, torch.full_like(curr_level, self.stabilization_level - 1), curr_level)
        orig_x = x.clone()
        stabilized = self.q_sample(x, clipped, torch.zeros_like(x))
        x = torch.where((curr_level < 0)[..., None, None, None], stabilized, orig_x)
        pred_noise, x_start, _ = self.model_predictions(x, clipped, actions, poses, memory_roles, memory_mask, role_lengths)

        curr_level, next_level = curr_level[:n_target], next_level[:n_target]
        alpha_next = torch.where(next_level < 0, torch.ones_like(next_level), self.alphas_cumprod[next_level])
        x_pred = x_start * alpha_next.sqrt()[..., None, None, None] + pred_noise * (1 - alpha_next).sqrt()[..., None, None, None]
        return torch.where((curr_level == next_level)[..., None, None, None], orig_x[:n_target], x_pred)
