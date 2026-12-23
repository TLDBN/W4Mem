from pathlib import Path

import numpy as np
import torch

from .memory import ROLES, history, select_anchors, select_complementary, select_revisit

ACTION_DIM = 25


def convert_actions(raw):
    """Raw MineDojo actions [N, 8] -> 25-d action vectors (forward/back/left/right, camera, drop, hotbar.1)."""
    actions = np.zeros((len(raw), ACTION_DIM), dtype=np.float32)
    actions[raw[:, 0] == 1, 11] = 1
    actions[raw[:, 0] == 2, 12] = 1
    actions[raw[:, 4] == 11, 16] = -1
    actions[raw[:, 4] == 13, 16] = 1
    actions[raw[:, 3] == 11, 15] = -1
    actions[raw[:, 3] == 13, 15] = 1
    actions[raw[:, 5] == 6, 24] = 1
    actions[raw[:, 5] == 1, 24] = 1
    actions[raw[:, 1] == 1, 13] = 1
    actions[raw[:, 1] == 2, 14] = 1
    actions[raw[:, 7] == 1, 2] = 1
    return actions


def load_actions_poses(path):
    with np.load(path) as data:
        actions = convert_actions(data["actions"])
        poses = data["poses"].astype(np.float32)
    poses[0, 1] = poses[1, 1]
    poses[:, 4] = -poses[:, 4]
    poses[:, 3:5] = np.remainder(poses[:, 3:5] + 180.0, 360.0) - 180.0
    return actions, poses


def _random_frames(pool, count):
    if count <= 0 or len(pool) == 0:
        return np.empty((0,), dtype=np.int64)
    return np.random.choice(pool, size=count, replace=True).astype(np.int64)


class MinecraftDataset(torch.utils.data.Dataset):
    """Precomputed VAE latents of the Minecraft clips.

    The first ``frame_offset`` frames of every clip are skipped. A training item is a target window of
    ``n_frames`` frames followed by its memory slots [anchor][complementary][revisit]; anchors come from
    the ``history_frames`` frames right before the window. An evaluation item is a whole clip of
    ``eval_frames`` frames: ``context_frames`` observed frames followed by the frames to generate.
    """

    def __init__(self, cfg, memory_cfg, split, wo_updown=False):
        self.cfg = cfg
        self.memory_cfg = memory_cfg
        self.split = split
        self.root = Path(cfg.root)
        self.latent_root = Path(cfg.latent_root)
        if split == "test":
            self.paths = [self.root / f"{name}.npz" for name in Path(cfg.test_clips).read_text().split()]
        else:
            self.paths = sorted((self.root / split).rglob("*.npz"))
        if wo_updown:
            self.paths = [path for path in self.paths if "w_updown" not in str(path.relative_to(self.root))]
        if split == "training":
            first_target = cfg.frame_offset + cfg.history_frames
            lengths = np.array([np.load(self.latent_path(path), mmap_mode="r").shape[0] for path in self.paths])
            clips = np.minimum(lengths - first_target - cfg.n_frames + 1, cfg.train_frames - cfg.history_frames - cfg.n_frames + 1)
            self.cum_clips = np.cumsum(clips)

    def latent_path(self, path):
        relative = path.relative_to(self.root)
        return self.latent_root / relative.parent / f"{relative.stem}_vae_feature.npy"

    def name(self, index):
        return self.paths[index].relative_to(self.root).with_suffix("").as_posix()

    def __len__(self):
        return int(self.cum_clips[-1]) if self.split == "training" else len(self.paths)

    def __getitem__(self, index):
        if self.split != "training":
            return self.clip(index)
        file_index = int(np.searchsorted(self.cum_clips, index, side="right"))
        offset = index - (int(self.cum_clips[file_index - 1]) if file_index else 0)
        return self.window(self.paths[file_index], self.cfg.frame_offset + self.cfg.history_frames + offset)

    def window(self, path, start):
        cfg, mem = self.cfg, self.memory_cfg
        latents = np.load(self.latent_path(path), mmap_mode="r")
        actions, poses = load_actions_poses(path)
        targets = np.arange(start, start + cfg.n_frames)
        anchor_candidates = np.arange(max(cfg.frame_offset, start - cfg.history_frames), start)

        memory = {"anchor": select_anchors(poses, anchor_candidates, mem.anchor)}
        memory["revisit"] = select_revisit(poses, targets[-1], cfg.frame_offset, mem)
        memory["complementary"] = select_complementary(poses, targets[-1], cfg.frame_offset, memory["revisit"], mem)
        if np.random.random() < mem.dropout:
            pool = history(targets[0], cfg.frame_offset, mem)
            memory["anchor"] = _random_frames(anchor_candidates, mem.anchor)
            memory["complementary"] = _random_frames(pool[~np.isin(pool, memory["revisit"])], mem.complementary)
            memory["revisit"] = _random_frames(pool, mem.revisit)

        indices, masks = [targets], {}
        for role in ROLES:
            slots = np.full(mem[role], -1, dtype=np.int64)
            slots[: len(memory[role])] = memory[role]
            indices.append(slots)
            masks[role] = torch.from_numpy(slots >= 0)
        indices = np.concatenate(indices)
        valid = indices >= 0
        frame_latents = np.zeros((len(indices), *latents.shape[1:]), dtype=latents.dtype)
        frame_latents[valid] = latents[indices[valid]]
        frame_poses = np.zeros((len(indices), poses.shape[1]), dtype=np.float32)
        frame_poses[valid] = poses[indices[valid]]
        frame_poses[:, :3] -= poses[start, :3]
        return {
            "latents": torch.from_numpy(frame_latents).float(),
            "actions": torch.from_numpy(actions[targets]),
            "poses": torch.from_numpy(frame_poses),
            "masks": masks,
        }

    def clip(self, index):
        path = self.paths[index]
        frames = np.arange(self.cfg.frame_offset, self.cfg.frame_offset + self.cfg.eval_frames)
        actions, poses = load_actions_poses(path)
        frame_poses = poses[frames]
        frame_poses[:, :3] -= poses[frames[0], :3]
        return {
            "latents": torch.from_numpy(np.load(self.latent_path(path), mmap_mode="r")[frames]).float(),
            "actions": torch.from_numpy(actions[frames]),
            "poses": torch.from_numpy(frame_poses),
            "index": index,
        }
