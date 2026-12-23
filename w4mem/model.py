from pathlib import Path

import imageio
import lightning.pytorch as pl
import numpy as np
import torch
import wandb
from einops import rearrange
from lightning.pytorch.loggers import WandbLogger
from safetensors.torch import load_file
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from tqdm import tqdm

from .dmc import sample_memory_levels, structured_corruption
from .memory import select_anchors, select_memory
from .models.diffusion import Diffusion
from .models.dit import ROLE_IDS, ROLES
from .models.vae import SCALING_FACTOR, AutoencoderKL

MEMORY_MODULES = (".r_attn_memory.", ".r_adaLN_modulation.", ".r_mlp.")


def is_memory_parameter(name):
    return any(marker in name for marker in MEMORY_MODULES)


def save_video(path, frames, fps=15):
    """Write frames [T, C, H, W] in [0, 1] as an H.264 mp4."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    frames = frames.float().clamp(0.0, 1.0).mul(255.0).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    with imageio.get_writer(path, fps=fps, codec="libx264", quality=8, pixelformat="yuv420p", macro_block_size=1) as writer:
        for frame in frames:
            writer.append_data(frame)


def load_state_dict(path, prefix="diffusion_model.model."):
    """Weights from a .safetensors file, or the matching sub-state of a Lightning checkpoint."""
    if str(path).endswith(".safetensors"):
        return load_file(path)
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=False)["state_dict"]
    return {key[len(prefix) :]: value for key, value in state.items() if key.startswith(prefix)}


class W4Mem(pl.LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.diffusion_model = Diffusion(cfg.model)
        self.vae = AutoencoderKL().requires_grad_(False)
        self.lpips = LearnedPerceptualImagePatchSimilarity(normalize=True)
        self.slots = {role: cfg.memory[role] for role in ROLES}
        self.test_rows = []

    def load_pretrained(self, dit_path, vae_path):
        """Initialize from a memory-free DiT (Oasis); the new memory blocks start as identity maps."""
        self.diffusion_model.model.load_state_dict(load_state_dict(dit_path), strict=False)
        self.diffusion_model.model.zero_memory_gates()
        self.vae.load_state_dict(load_file(vae_path))

    def load_weights(self, dit_path, vae_path):
        self.diffusion_model.model.load_state_dict(load_state_dict(dit_path))
        self.vae.load_state_dict(load_file(vae_path))

    def set_trainable(self, train_dit):
        for name, param in self.diffusion_model.named_parameters():
            param.requires_grad_(train_dit or is_memory_parameter(name))

    def configure_optimizers(self):
        groups = {"memory": [], "dit": []}
        for name, param in self.diffusion_model.named_parameters():
            groups["memory" if is_memory_parameter(name) else "dit"].append(param)
        optim = self.cfg.optim
        return torch.optim.AdamW(
            [{"params": params, "name": name} for name, params in groups.items()],
            lr=optim.lr,
            weight_decay=optim.weight_decay,
            betas=tuple(optim.betas),
        )

    def learning_rate(self, group, step):
        """Linear warmup per group; the DiT group starts when the full DiT becomes trainable."""
        optim = self.cfg.optim
        start, lr = (optim.dit_start_step, optim.dit_lr) if group == "dit" else (0, optim.lr)
        if step < start:
            return 0.0
        return lr * min(1.0, (step - start + 1) / optim.warmup_steps)

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure):
        for group in optimizer.param_groups:
            group["lr"] = self.learning_rate(group["name"], self.trainer.global_step)
        optimizer.step(closure=optimizer_closure)

    def route(self, masks, levels):
        """Coarse-to-fine routing: anchors are read at high noise, complementary views at low noise."""
        high = levels.float().mean(dim=0) >= self.diffusion_model.timesteps / 2.0
        gates = {"all": torch.ones_like(high), "high": high, "low": ~high}
        return {role: masks[role] & gates[self.cfg.model.noise_route[role]][:, None] for role in ROLES}

    def training_step(self, batch, batch_idx):
        latents = batch["latents"].transpose(0, 1).contiguous()
        poses = batch["poses"].transpose(0, 1).contiguous()
        n_target, batch_size = batch["actions"].shape[1], latents.shape[1]
        actions = torch.zeros((latents.shape[0], batch_size, batch["actions"].shape[-1]), device=self.device)
        actions[1:n_target] = batch["actions"].transpose(0, 1)[1:]
        roles = torch.cat([torch.full((self.slots[role], batch_size), ROLE_IDS[role], device=self.device) for role in ROLES])

        target_levels = torch.randint(0, self.diffusion_model.timesteps, (n_target, batch_size), device=self.device)
        masks = self.route(batch["masks"], target_levels)
        memory_mask = torch.cat([masks[role] for role in ROLES], dim=1)
        dmc = self.cfg.model.dmc
        memory_levels, stable = sample_memory_levels(self.diffusion_model, target_levels, memory_mask.T, dmc.stable_probability)
        memory = structured_corruption(self.diffusion_model, latents[n_target:], target_levels, memory_mask.T, stable, dmc.structured)

        loss = self.diffusion_model(
            torch.cat([latents[:n_target], memory]),
            actions,
            torch.cat([target_levels, memory_levels]),
            poses,
            roles,
            memory_mask,
            list(self.slots.values()),
            stable,
        ).mean()
        self.log("training/loss", loss, prog_bar=True)
        return loss

    @torch.no_grad()
    def rollout(self, latents, actions, poses, generators):
        """Generate every frame after the context autoregressively. Inputs are [T, B, ...]."""
        cfg = self.cfg.model
        n_context, window = cfg.context_frames, cfg.window
        n_frames, batch_size = latents.shape[:2]
        pred = latents.clone()
        poses_cpu = poses.cpu().numpy()
        anchors = [select_anchors(poses[:n_context, b], np.arange(n_context), self.slots["anchor"]) for b in range(batch_size)]
        real_steps = torch.linspace(-1, self.diffusion_model.timesteps - 1, steps=cfg.sampling_timesteps + 1, device=pred.device).long()

        for frame in tqdm(range(n_context, n_frames), desc="rollout", unit="frame", leave=False):
            noise = torch.stack([torch.randn(pred.shape[2:], device=pred.device, dtype=pred.dtype, generator=g)[None] for g in generators], dim=1)
            pred[frame : frame + 1] = noise.clamp(-cfg.clip_noise, cfg.clip_noise)

            index = {role: torch.full((batch_size, n), -1, dtype=torch.long, device=pred.device) for role, n in self.slots.items()}
            for b in range(batch_size):
                for role, frames in select_memory(poses_cpu[:, b], frame, 0, anchors[b], self.cfg.memory).items():
                    frames = frames[: self.slots[role]]
                    index[role][b, : len(frames)] = torch.as_tensor(frames, device=pred.device)
            masks = {role: index[role] >= 0 for role in ROLES}
            batch_index = torch.arange(batch_size, device=pred.device)
            memory_latents = {role: pred[index[role].clamp(min=0).T, batch_index] * masks[role].T[..., None, None, None] for role in ROLES}
            memory_poses = {role: poses[index[role].clamp(min=0).T, batch_index] * masks[role].T[..., None] for role in ROLES}

            start = frame + 1 - window
            x = pred[start : frame + 1]
            for level in range(cfg.sampling_timesteps, 0, -1):
                routed = self.route(masks, real_steps[level].view(1, 1))
                active = [role for role in ROLES if routed[role].any()]
                n_memory = sum(self.slots[role] for role in active)
                levels = torch.zeros((window + n_memory, batch_size), dtype=torch.long, device=pred.device)
                curr_levels, next_levels = levels.clone(), levels.clone()
                curr_levels[window - 1], next_levels[window - 1] = level, level - 1
                x = self.diffusion_model.sample_step(
                    torch.cat([x, *[memory_latents[role] for role in active]]),
                    torch.cat([actions[start : frame + 1], actions.new_zeros((n_memory, batch_size, actions.shape[-1]))]),
                    curr_levels,
                    next_levels,
                    torch.cat([poses[start : frame + 1], *[memory_poses[role] for role in active]]),
                    torch.cat([torch.full((self.slots[role], batch_size), ROLE_IDS[role], device=pred.device) for role in active])
                    if active
                    else levels[:0],
                    torch.cat([routed[role] for role in active], dim=1) if active else masks["anchor"][:, :0],
                    [self.slots[role] if role in active else 0 for role in ROLES],
                )
            pred[start : frame + 1] = x
        return pred

    def decode(self, latents):
        frames = latents.shape[0]
        x = rearrange(latents, "t b c h w -> (t b) (h w) c")
        x = (self.vae.decode(x / SCALING_FACTOR) + 1) / 2
        return rearrange(x, "(t b) c h w -> t b c h w", t=frames)

    def frame_metrics(self, pred, gt):
        """Per-frame MSE, PSNR and LPIPS [F, B] of decoded frames in [0, 1]."""
        pred, gt = pred.float().clamp(0.0, 1.0), gt.float().clamp(0.0, 1.0)
        mse = (pred - gt).square().flatten(start_dim=2).mean(dim=2)
        psnr = -10.0 * torch.log10(mse.clamp_min(torch.finfo(mse.dtype).eps))
        lpips = torch.cat(
            [self.lpips.net(p, g, normalize=True).reshape(-1) for p, g in zip(pred.flatten(0, 1).split(16), gt.flatten(0, 1).split(16))]
        ).float().view(mse.shape)
        return mse, psnr, lpips

    def generate(self, batch):
        latents, actions, poses = (batch[key].transpose(0, 1) for key in ("latents", "actions", "poses"))
        generators = [torch.Generator(device=self.device).manual_seed(self.cfg.seed * 1_000_000 + int(i)) for i in batch["index"]]
        pred = self.rollout(latents, actions, poses, generators)
        n_context = self.cfg.model.context_frames
        pred_frames, gt_frames = self.decode(pred[n_context:]), self.decode(latents[n_context:])
        return pred_frames, gt_frames, self.frame_metrics(pred_frames, gt_frames)

    def validation_step(self, batch, batch_idx):
        pred_frames, gt_frames, (mse, psnr, lpips) = self.generate(batch)
        self.log_dict({"validation/mse": mse.mean(), "validation/psnr": psnr.mean(), "validation/lpips": lpips.mean()}, sync_dist=True)
        if batch_idx == 0 and self.global_rank == 0:
            path = f"{self.trainer.default_root_dir}/videos/validation/step{self.global_step:06d}.mp4"
            save_video(path, torch.cat([pred_frames[:, 0], gt_frames[:, 0]], dim=-1))
            if isinstance(self.logger, WandbLogger):
                self.logger.experiment.log({"validation/video": wandb.Video(path), "trainer/global_step": self.global_step})

    def test_step(self, batch, batch_idx):
        pred_frames, gt_frames, metrics = self.generate(batch)
        dataset = self.trainer.test_dataloaders.dataset
        for b, index in enumerate(batch["index"].tolist()):
            name = dataset.name(index).replace("/", "_")
            save_video(f"{self.trainer.default_root_dir}/videos/pred/{index:04d}_{name}.mp4", pred_frames[:, b])
            save_video(f"{self.trainer.default_root_dir}/videos/gt/{index:04d}_{name}.mp4", gt_frames[:, b])
        self.test_rows.append(torch.stack([batch["index"].to(metrics[0])] + [metric.mean(dim=0) for metric in metrics], dim=1))

    def on_test_epoch_end(self):
        rows = self.all_gather(torch.cat(self.test_rows)).reshape(-1, 4).cpu()
        self.test_rows.clear()
        if self.global_rank != 0:
            return
        dataset = self.trainer.test_dataloaders.dataset
        rows = {int(row[0]): row[1:].tolist() for row in rows}
        mean = np.mean(list(rows.values()), axis=0).tolist()
        lines = ["clip,mse,psnr,lpips"] + [",".join(map(str, [dataset.name(i), *values])) for i, values in sorted(rows.items())]
        lines.append(",".join(map(str, ["mean", *mean])))
        with open(f"{self.trainer.default_root_dir}/metrics.csv", "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"{len(rows)} clips  MSE {mean[0]:.5f}  PSNR {mean[1]:.3f}  LPIPS {mean[2]:.4f}")
