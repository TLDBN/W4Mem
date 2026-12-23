#!/usr/bin/env bash
# Trains W4Mem from the Oasis-500M DiT on all GPUs of one node (global batch 128 on 8 GPUs).
# Extra arguments are Hydra overrides, e.g. wandb.mode=offline.
# For several nodes, start one process per GPU with srun or torchrun and add num_nodes=<N>.

DATA=data/minecraft
OASIS=checkpoints/oasis500m.safetensors
VAE=checkpoints/vit-l-20.safetensors

python main.py \
    task=train \
    name=w4mem_minecraft \
    dataset.root=$DATA \
    checkpoints.oasis=$OASIS \
    checkpoints.vae=$VAE \
    "$@"
