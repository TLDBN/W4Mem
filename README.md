<div align="center">

# W⁴Mem: Relevance, Reliability, and Timing for Long-Horizon Video World Memory [🔥&nbsp;ICLR&nbsp;2027]

[Bonan Ding](https://github.com/TLDBN)<sup>1</sup>, [Abdelrahman M. Shaker](https://amshaker.github.io/)<sup>1</sup>,
[Mubarak Shah](https://www.crcv.ucf.edu/person/mubarak-shah/)<sup>2</sup>, [Salman Khan](https://salman-h-khan.github.io/)<sup>1</sup>,
[Fahad Shahbaz Khan](https://scholar.google.es/citations?user=zvaeYnUAAAAJ&hl=en)<sup>1,3</sup>

<sup>1</sup>Mohamed bin Zayed University of Artificial Intelligence &nbsp;&nbsp; <sup>2</sup>University of Central Florida &nbsp;&nbsp; <sup>3</sup>Linköping&nbsp;University

[![Paper](https://img.shields.io/badge/%F0%9F%93%84%20Paper-ICLR%202027-b31b1b)](https://arxiv.org/abs/2612.35621)
[![Project Page](https://img.shields.io/badge/%F0%9F%8C%90%20Project-Page-green)](https://tldbn.github.io/W4Mem-page/)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow)](https://huggingface.co/BonanDing/W4Mem)

**Extending autoregressive interactive world models to 10,000+ frames of stable generation, with scenes that stay consistent when revisited.**

<img src="assets/loop_10000.webp" width="100%" alt="W⁴Mem generating 10,000 frames on a savanna and an ice plains test clip, next to the recording, while the camera walks the recorded path back and forth; keys in the W⁴Mem panels show its actions.">

</div>

## 📖 Abstract

Video world models can generate realistic short sequences but often lose scene identity over long rollouts. As early
observations leave the local context, the model relies only on its own imperfect predictions. Current methods use
memory beyond the local context to support longer-term generation, but mainly focus on how past information is stored
or retrieved. We instead study three factors that affect how memory is used during generation, namely relevance,
reliability, and timing. We propose W⁴Mem to jointly address these three issues. W⁴Mem retrieves memory into three
roles: anchors from the prefix input, revisits that cover the target view, and complementary views. A unified reader
then combines these memories with role and geometry. During training, we distort memory based on the target noise
level, showing the model imperfect memory without requiring real rollouts. We also control when each memory is read
based on its role at the current noise level. When using the same backbone and memory budget as the baseline, our
W⁴Mem reduces MSE by 36.1%, LPIPS by 35.6%, and FID by 82.0%, while improving PSNR by 3.68 dB on 500-frame Minecraft
rollouts, averaged over 2 seeds. W⁴Mem also achieves state-of-the-art performance on a 300-frame RealEstate10K loop
with 100 frames forward and 200 frames back. Our extensive experiments show that long-horizon consistency depends not
only on retaining memory, but also on its relevance, reliability, and timing.

## 🧠 Method

W⁴Mem answers three questions about long-horizon memory:

- 🎯 **Relevance: which frames to retrieve.** Memory is split into roles: *anchors* from the observed prefix,
  *revisits* that cover the target view, and *complementary views* that see the same area from other viewpoints.
  A unified reader combines them using role embeddings and target-relative camera geometry.
- 🛡️ **Reliability: what fidelity to train with.** *Diffused Memory Conditioning* (DMC) corrupts memory during training
  according to the target's noise level.
- ⏱️ **Timing: when to read it.** *Denoising-stage routing* reads anchors at high noise, complementary views at low noise
  and revisits at every step, and skips inactive memory at inference.

<p align="center">
  <img src="assets/method.jpg" width="100%" alt="W⁴Mem pipeline: role-factorized retrieval, diffused memory conditioning, denoising-stage routing and the unified memory reader in every DiT block.">
</p>

## 🎬 Benchmark comparison

<p align="center">
  <img src="assets/rollouts_500.webp" width="100%" alt="Ground truth, WorldMem and W⁴Mem side by side over 500 generated frames on desert, plains and savanna test clips, with the recorded actions as keys in each panel.">
</p>

Each model observes 600 frames of a test clip and generates the next 500 from the recorded actions, shown as keys in
each panel.

<p align="center">
  <img src="assets/teaser.jpg" width="100%" alt="A 500-frame Minecraft rollout and a RealEstate10K revisit comparing Oasis, DFoT, WorldMem and W⁴Mem.">
</p>

## 🔍 Model details

W⁴Mem extends the Oasis-500M spatio-temporal DiT with a memory attention in every block. Each new frame is denoised
in 20 DDIM steps from the 7 most recent frames, the player's action and 8 memory frames:

| Role | Slots | Retrieved from | Read at denoising steps |
|---|:---:|---|---|
| Anchor | 2 | pose-diverse frames of the observed prefix, fixed for the whole rollout | t ≥ 500 (high noise) |
| Complementary view | 4 | earlier frames that overlap the target area from new viewpoints | t < 500 (low noise) |
| Revisit | 2 | earlier frames that best cover the target's field of view | all |

- **Unified memory reader.** Keys carry the memory tokens, a role embedding and the Plücker rays of each memory view
  in the target camera; values carry only the visual tokens. A per-role logit correction is applied to the memory
  logits.
- **DMC with structured corruption.** During training, 25% of the memory slots stay clean. The others receive one or
  two structured perturbations (blur, channel drift, affine warp, a patch copied from another memory frame) and are
  then diffused between the stabilization level and the target's noise level. At inference, the memory inputs bypass
  this corruption step.

## 🛠️ Installation

```bash
conda create -n w4mem python=3.10 -y
conda activate w4mem
pip install -r requirements.txt
```

The requirements target Python 3.10 and PyTorch 2.4.1 with CUDA 12.1.

## 📦 Data

Download the [WorldMem Minecraft dataset](https://huggingface.co/datasets/zeqixiao/worldmem_minecraft_dataset) into
`data/minecraft`. Every clip is a 1,501-frame `.mp4` at 640×360 with an `.npz` of actions and camera poses:

```
data/minecraft
├── training/      11,818 clips
├── validation/    16 clips
└── test/          473 clips (the 300 evaluation clips are listed in assets/minecraft_test_300.txt)
```

The model works on VAE latents, so encode the clips once before training or inference.

```bash
python -m scripts.extract_latents --root data/minecraft                # all splits, for training
python -m scripts.extract_latents --root data/minecraft --splits test  # test split only, for inference
```

To use several GPUs, start one process per GPU with `--rank` and `--world-size`:

```bash
for RANK in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$RANK python -m scripts.extract_latents --rank $RANK --world-size 8 &
done
wait
```

For inference alone, the `.npz` files of the test clips and the stored latents of the 300 evaluation clips (8.3 GB) are
enough. The reference numbers below were computed from these latents; encoding the clips again matches them only up to
fp16 rounding on some clips.

```bash
hf download zeqixiao/worldmem_minecraft_dataset --repo-type dataset --include "test/*.npz" --local-dir data/minecraft
hf download BonanDing/W4Mem-minecraft-latents --repo-type dataset --include "vae_features/*" --local-dir data/minecraft
```

## 🤗 Weights

Put the weights in `checkpoints/`:

| File | Source | Used for |
|---|---|---|
| `oasis500m.safetensors` | [Etched/oasis-500m](https://huggingface.co/Etched/oasis-500m) | DiT initialization (training) |
| `vit-l-20.safetensors` | [Etched/oasis-500m](https://huggingface.co/Etched/oasis-500m) | VAE (training and inference) |
| `w4mem_minecraft.safetensors` | [BonanDing/W4Mem](https://huggingface.co/BonanDing/W4Mem) | inference |

```bash
hf download Etched/oasis-500m oasis500m.safetensors vit-l-20.safetensors --local-dir checkpoints
hf download BonanDing/W4Mem w4mem_minecraft.safetensors --local-dir checkpoints
```

## 🏋️ Training

```bash
bash scripts/train.sh
```

Training runs for 200k steps with a global batch of 128 (16 clips per GPU on 8 GPUs). The first 10k steps train only
the memory modules on the frozen Oasis DiT. The full DiT trains after that, and clips with vertical camera motion
join the data at 40k steps.

Checkpoints are saved every 2,000 steps in `outputs/w4mem_minecraft/checkpoints/` (the newest 5 are kept), and
running the same command again resumes from the newest one. Logs and validation videos go to Weights & Biases. All
hyperparameters are in [`configurations/config.yaml`](configurations/config.yaml), and both scripts accept Hydra
overrides:

```bash
bash scripts/train.sh wandb.mode=offline training.batch_size=8
```

For several nodes, start one process per GPU with `srun` or `torchrun` and add `num_nodes=<N>`.

## 🎮 Inference

```bash
bash scripts/infer.sh
```

For each of the 300 test clips, the model observes 600 frames and generates the next 500 from the recorded actions.
Predicted and ground-truth videos are written to `outputs/w4mem_minecraft_test300/videos/`, and per-clip MSE, PSNR
and LPIPS to `outputs/w4mem_minecraft_test300/metrics.csv`. Clips are split over all visible GPUs. The initial noise
of each clip is seeded by its index.

To limit the number of clips per GPU:

```bash
bash scripts/infer.sh test.limit_batches=2
```

The following table reports MSE, PSNR, LPIPS and FID for the released checkpoint on 50 test clips
(`test.limit_batches=50` on one GPU). FID is computed with TorchMetrics (2048-d Inception features) over all 25,000
frames of `videos/pred` against `videos/gt`.

| MSE ↓ | PSNR ↑ | LPIPS ↓ | FID ↓ |
|:---:|:---:|:---:|:---:|
| 0.0409 | 21.28 | 0.296 | 11.67 |

To evaluate a training checkpoint, pass
`checkpoints.w4mem=outputs/w4mem_minecraft/checkpoints/<file>.ckpt`.

## 🗂️ Repository structure

```
├── main.py                       entry point (task=train or task=infer)
├── configurations/config.yaml    all hyperparameters
├── scripts/
│   ├── train.sh
│   ├── infer.sh
│   └── extract_latents.py        VAE latents of the dataset
├── assets/minecraft_test_300.txt the 300 evaluation clips
└── w4mem/
    ├── run.py                    training curriculum, checkpointing and inference
    ├── model.py                  training step, autoregressive rollout and metrics
    ├── memory.py                 anchor, complementary-view and revisit retrieval
    ├── dmc.py                    diffused memory conditioning with structured corruption
    ├── dataset.py                latents, actions and poses of the Minecraft clips
    ├── camera.py                 camera poses and intrinsics
    └── models/
        ├── dit.py                spatio-temporal DiT with the unified memory reader
        ├── diffusion.py          v-prediction diffusion and DDIM sampling
        ├── attention.py          spatial and temporal attention
        ├── rotary.py             rotary position embeddings
        └── vae.py                Oasis ViT-L/20 VAE
```

## 🙏 Acknowledgements

- [Open-Oasis](https://github.com/etched-ai/open-oasis): DiT and VAE architecture and pretrained weights.
- [Diffusion Forcing](https://github.com/buoyancy99/diffusion-forcing): diffusion training and sampling.
- [WorldMem](https://github.com/xizaoqu/WorldMem): the Minecraft dataset and the baseline we compare against.

## 📜 License

The code is released under the S-Lab License 1.0 (see [LICENSE.md](LICENSE.md)), which permits non-commercial use.

## 📚 Citation

```bibtex
@inproceedings{w4mem,
  title     = {W$^4$Mem: Relevance, Reliability, and Timing for Long-Horizon Video World Memory},
  author    = {Ding, Bonan and Shaker, Abdelrahman M. and Shah, Mubarak and Khan, Salman and Khan, Fahad Shahbaz},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027}
}
```

<p align="center">
  <a href="https://www.ival-mbzuai.net"><img src="assets/logos/ival.png" alt="IVAL: Intelligent Visual Analytics Lab" height="88"></a>
  &nbsp;&nbsp;&nbsp;
  <a href="https://github.com/mbzuai-oryx"><img src="assets/logos/oryx.png" alt="ORYX on GitHub" height="88"></a>
  &nbsp;&nbsp;&nbsp;
  <a href="https://mbzuai.ac.ae"><img src="assets/logos/mbzuai.png" alt="MBZUAI: Mohamed bin Zayed University of Artificial Intelligence" height="88"></a>
</p>
