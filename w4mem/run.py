import os
import re
from pathlib import Path

import lightning.pytorch as pl
import torch
import wandb
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.strategies import DDPStrategy
from lightning.pytorch.utilities import rank_zero_only
from torch.utils.data import DataLoader

from .dataset import MinecraftDataset
from .model import W4Mem

torch.set_float32_matmul_precision("high")


def strategy():
    # Rotary frequencies of the temporal attention are cached and receive no gradient once the full DiT trains.
    return DDPStrategy(find_unused_parameters=True) if torch.cuda.device_count() > 1 else "auto"


def wandb_logger(cfg, out):
    if cfg.wandb.mode == "disabled":
        return False
    id_file = out / "wandb_id.txt"
    if rank_zero_only.rank == 0 and not id_file.exists():
        out.mkdir(parents=True, exist_ok=True)
        id_file.write_text(wandb.util.generate_id())
    return WandbLogger(
        name=cfg.name,
        project=cfg.wandb.project,
        entity=cfg.wandb.entity,
        id=id_file.read_text().strip() if id_file.exists() else None,
        save_dir=str(out),
        offline=cfg.wandb.mode == "offline",
        resume="allow",
    )


def curriculum(cfg):
    """(start, end) step ranges; each range has a fixed trainable set and dataset."""
    max_steps = cfg.training.max_steps
    switches = {step for step in (cfg.optim.dit_start_step, cfg.training.updown_start_step) if step < max_steps}
    start = 0
    for end in sorted(switches | {max_steps}):
        yield start, end
        start = end


def checkpoint_step(path):
    return int(re.search(r"step(\d+)", path.stem).group(1))


def latest_checkpoint(directory):
    checkpoints = sorted(directory.glob("*.ckpt"), key=checkpoint_step)
    return (checkpoint_step(checkpoints[-1]), checkpoints[-1]) if checkpoints else (0, None)


class LatestCheckpoints(ModelCheckpoint):
    """Saves every ``every_n_train_steps`` steps and keeps the newest ``keep`` checkpoints of the directory,
    including those written before a resume or by an earlier curriculum stage."""

    def __init__(self, keep, **kwargs):
        super().__init__(save_top_k=-1, **kwargs)
        self.keep = keep

    def _save_checkpoint(self, trainer, filepath):
        super()._save_checkpoint(trainer, filepath)
        for path in sorted(Path(self.dirpath).glob("*.ckpt"), key=checkpoint_step)[: -self.keep]:
            self._remove_checkpoint(trainer, str(path))


def train(cfg):
    """Memory modules first train alone on a frozen Oasis DiT, then the whole DiT trains; vertical
    camera motion (w_updown clips) joins the data at ``updown_start_step``."""
    out = Path(HydraConfig.get().runtime.output_dir)
    pl.seed_everything(cfg.seed, workers=True)
    model = W4Mem(cfg)
    step, resume = latest_checkpoint(out / "checkpoints")
    if resume is None:
        model.load_pretrained(cfg.checkpoints.oasis, cfg.checkpoints.vae)

    logger = wandb_logger(cfg, out)
    workers = min(os.cpu_count(), cfg.dataset.num_workers)
    validation = DataLoader(MinecraftDataset(cfg.dataset, cfg.memory, "validation"), batch_size=1, num_workers=workers, persistent_workers=True)
    for start, end in curriculum(cfg):
        if step >= end:
            continue
        model.set_trainable(start >= cfg.optim.dit_start_step)
        dataset = MinecraftDataset(cfg.dataset, cfg.memory, "training", wo_updown=start < cfg.training.updown_start_step)
        training = DataLoader(dataset, batch_size=cfg.training.batch_size, shuffle=True, num_workers=workers, persistent_workers=True)
        checkpoint = LatestCheckpoints(
            cfg.training.keep_checkpoints,
            dirpath=out / "checkpoints",
            filename="epoch{epoch}_step{step}",
            auto_insert_metric_name=False,
            every_n_train_steps=cfg.training.checkpoint_every,
        )
        trainer = pl.Trainer(
            accelerator="gpu",
            devices="auto",
            num_nodes=cfg.num_nodes,
            strategy=strategy(),
            precision=cfg.training.precision,
            max_epochs=-1,
            max_steps=end,
            gradient_clip_val=cfg.optim.gradient_clip_val,
            val_check_interval=cfg.training.val_every,
            limit_val_batches=cfg.training.val_batches,
            num_sanity_val_steps=0,
            logger=logger,
            callbacks=[checkpoint],
            default_root_dir=out,
        )
        trainer.fit(model, training, validation, ckpt_path=resume)
        if trainer.global_step < end:
            return
        step, resume = latest_checkpoint(out / "checkpoints")
        if step < end:
            resume = out / "checkpoints" / f"epoch{trainer.current_epoch}_step{end}.ckpt"
            trainer.save_checkpoint(resume)


def infer(cfg):
    out = Path(HydraConfig.get().runtime.output_dir)
    model = W4Mem(cfg)
    model.load_weights(cfg.checkpoints.w4mem, cfg.checkpoints.vae)
    dataset = MinecraftDataset(cfg.dataset, cfg.memory, "test")
    loader = DataLoader(dataset, batch_size=cfg.test.batch_size, num_workers=min(os.cpu_count(), cfg.test.num_workers))
    trainer = pl.Trainer(
        accelerator="gpu",
        devices="auto",
        num_nodes=cfg.num_nodes,
        strategy="ddp" if torch.cuda.device_count() > 1 else "auto",
        precision=cfg.test.precision,
        limit_test_batches=cfg.test.limit_batches,
        logger=False,
        default_root_dir=out,
    )
    trainer.test(model, loader)
