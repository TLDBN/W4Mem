"""Diffused Memory Conditioning (DMC) with structured corruption.

During training a memory slot is either kept clean (probability ``stable_probability``) and enters at the
stabilization level used at inference, or it is corrupted. A corrupted slot first receives structured
latent perturbations (blur, channel drift, warp, stale patch) and is then diffused to a log-SNR drawn
uniformly between the cleanest target and the stabilization level. Both severities are drawn
independently and conditioned on the query.
"""

import math

import torch
import torch.nn.functional as F

STRUCTURED_OPERATORS = ("blur", "channel", "warp", "patch")


def query_logsnr(diffusion, target_levels):
    logsnr = diffusion.ascending_logsnr
    return logsnr[len(logsnr) - 1 - target_levels].max(dim=0).values


def stable_logsnr(diffusion):
    logsnr = diffusion.ascending_logsnr
    return logsnr[len(logsnr) - diffusion.stabilization_level]


def sample_memory_levels(diffusion, target_levels, memory_valid, stable_probability):
    """Diffusion timesteps [M, B] of the memory slots and the mask of slots that stay clean."""
    query, stable = query_logsnr(diffusion, target_levels), stable_logsnr(diffusion)
    draws = torch.rand((*memory_valid.shape, 2), device=target_levels.device, dtype=torch.float32)
    noisy_logsnr = query[None] + draws[..., 1] * (stable - query).clamp_min(0.0)[None]
    stable_mask = (draws[..., 0] < float(stable_probability)) | ~memory_valid
    return diffusion.logsnr_to_timestep(noisy_logsnr), stable_mask


def structured_corruption(diffusion, memory, target_levels, memory_valid, stable_mask, constants):
    """Perturb the corrupted slots of memory [M, B, C, H, W] with an independent query-conditioned severity."""
    logsnr = diffusion.ascending_logsnr
    query, stable = query_logsnr(diffusion, target_levels), stable_logsnr(diffusion)
    draws = torch.rand(memory_valid.shape, device=memory.device, dtype=torch.float32)
    sampled = query[None] + draws * (stable - query)[None]
    severity = ((stable - sampled) / (stable - logsnr[0])).clamp(0, 1)
    severity = severity.masked_fill(stable_mask | ~memory_valid, 0)
    return apply_structured_corruption(memory, severity, memory_valid, constants)


def _gaussian_blur(x, severity, sigma_max):
    count, channels, height, width = x.shape
    radius = math.ceil(3 * sigma_max)
    offsets = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    sigma = (severity * sigma_max).clamp_min(1e-4)
    kernel = torch.exp(-0.5 * (offsets[None] / sigma[:, None]).square())
    kernel = kernel / kernel.sum(dim=-1, keepdim=True)
    kernel = kernel.repeat_interleave(channels, dim=0)

    def reflected_indices(length):
        indices = torch.arange(-radius, length + radius, device=x.device)
        period = max(2 * (length - 1), 1)
        indices = indices.remainder(period)
        return torch.minimum(indices, period - indices)

    flat = x.reshape(1, count * channels, height, width)
    flat = F.conv2d(flat.index_select(-1, reflected_indices(width)), kernel[:, None, None, :], groups=count * channels)
    flat = F.conv2d(flat.index_select(-2, reflected_indices(height)), kernel[:, None, :, None], groups=count * channels)
    return flat.reshape_as(x)


def apply_structured_corruption(memory, severity, valid, constants):
    """Apply one or two randomly chosen operators per slot, scaled by its severity in [0, 1]."""
    slots, batch, channels, height, width = memory.shape
    if slots == 0:
        return memory
    count = slots * batch
    draws = torch.rand((count, 5), device=memory.device)
    ranks = draws[:, :4].argsort(dim=-1).argsort(dim=-1)
    selected = ranks < (1 + (draws[:, 4:] < 0.5).long())
    s = severity.reshape(count).float()

    def rand(shape):
        return torch.rand(shape, device=memory.device)

    with torch.autocast(device_type=memory.device.type, enabled=False):
        x = memory.float().reshape(count, channels, height, width)
        for index, name in enumerate(STRUCTURED_OPERATORS):
            if name == "blur":
                perturbed = _gaussian_blur(x, s, float(constants.blur_sigma))
            elif name == "channel":
                draws = 2 * rand((count, 2, channels, 1, 1)) - 1
                mean = x.mean(dim=(-2, -1), keepdim=True)
                std = x.std(dim=(-2, -1), correction=0, keepdim=True)
                perturbed = x + s[:, None, None, None] * (
                    draws[:, 0] * float(constants.channel_gain) * (x - mean) + draws[:, 1] * float(constants.channel_bias) * std
                )
            elif name == "warp":
                draws = (2 * rand((count, 4)) - 1) * s[:, None]
                angle = draws[:, 0] * math.radians(float(constants.rotation_degrees))
                scale = 1 + draws[:, 1] * float(constants.scale)
                cosine, sine = scale * angle.cos(), scale * angle.sin()
                translation = 2 * float(constants.translation_px)
                theta = torch.stack(
                    (cosine, -sine * height / width, draws[:, 2] * (translation / width), sine * width / height, cosine, draws[:, 3] * (translation / height)),
                    dim=-1,
                ).reshape(count, 2, 3)
                grid = F.affine_grid(theta, x.shape, align_corners=False)
                perturbed = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
            else:
                donor_valid = valid.T[None].expand(slots, -1, -1) & ~torch.eye(slots, device=memory.device, dtype=torch.bool)[:, None]
                donors = rand((slots, batch, slots)).masked_fill(~donor_valid, -1).argmax(dim=-1)
                donor = memory.float()[donors, torch.arange(batch, device=memory.device)].reshape_as(x)
                area = s * float(constants.patch_area)
                patch_hw = torch.round(area.sqrt()[:, None] * x.new_tensor([height, width])).long()
                centers = rand((count, 2)) * x.new_tensor([height, width])
                start = torch.floor(centers - patch_hw / 2).long().clamp_min(0)
                start = torch.minimum(start, patch_hw.new_tensor([height, width]) - patch_hw)
                rows = torch.arange(height, device=x.device)[None, :, None]
                cols = torch.arange(width, device=x.device)[None, None, :]
                patch = (
                    (rows >= start[:, 0, None, None])
                    & (rows < (start[:, 0] + patch_hw[:, 0])[:, None, None])
                    & (cols >= start[:, 1, None, None])
                    & (cols < (start[:, 1] + patch_hw[:, 1])[:, None, None])
                    & donor_valid.any(dim=-1).reshape(count, 1, 1)
                )
                perturbed = torch.where(patch[:, None], donor, x)
            x = torch.where(selected[:, index, None, None, None], perturbed, x)
    active = (valid & (severity > 0))[..., None, None, None]
    return torch.where(active, x.reshape_as(memory).to(memory.dtype), memory)
