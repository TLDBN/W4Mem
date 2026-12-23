"""Encode every Minecraft clip with the Oasis VAE into <root>/vae_features/<split>/.../<clip>_vae_feature.npy.

Run from the repository root as `python -m scripts.extract_latents`, one process per GPU with --rank / --world-size.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from einops import rearrange
from safetensors.torch import load_file
from tqdm import tqdm

from w4mem.models.vae import SCALING_FACTOR, AutoencoderKL


def read_frames(path):
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()
    return np.stack(frames)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/minecraft")
    parser.add_argument("--vae", default="checkpoints/vit-l-20.safetensors")
    parser.add_argument("--splits", nargs="+", default=["training", "validation", "test"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    args = parser.parse_args()

    vae = AutoencoderKL()
    vae.load_state_dict(load_file(args.vae))
    vae = vae.cuda().eval()
    root = Path(args.root)
    videos = sorted(path for split in args.splits for path in (root / split).rglob("*.mp4"))
    for video in tqdm(videos[args.rank :: args.world_size]):
        relative = video.relative_to(root)
        output = root / "vae_features" / relative.parent / f"{relative.stem}_vae_feature.npy"
        if output.exists():
            continue
        latents = []
        for frames in torch.from_numpy(read_frames(video)).split(args.batch_size):
            x = frames.cuda().permute(0, 3, 1, 2).float() / 255.0
            with torch.autocast("cuda", dtype=torch.float16):
                z = vae.encode(x * 2 - 1) * SCALING_FACTOR
            latents.append(rearrange(z, "b (h w) c -> b c h w", h=vae.seq_h).to(torch.float16).cpu())
        output.parent.mkdir(parents=True, exist_ok=True)
        np.save(output, torch.cat(latents).numpy())


if __name__ == "__main__":
    main()
