#!/usr/bin/env bash
# Rolls out 500 frames after 600 context frames on the 300 test clips and reports MSE / PSNR / LPIPS.
# Videos and per-clip metrics go to outputs/<name>/. Extra arguments are Hydra overrides, e.g.
# test.limit_batches=<N> for a quick run on N clips per GPU.

DATA=data/minecraft
W4MEM=checkpoints/w4mem_minecraft.safetensors
VAE=checkpoints/vit-l-20.safetensors

python main.py \
    task=infer \
    name=w4mem_minecraft_test300 \
    dataset.root=$DATA \
    checkpoints.w4mem=$W4MEM \
    checkpoints.vae=$VAE \
    "$@"
