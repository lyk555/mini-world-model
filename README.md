# mini-world-model

**English** | [中文](README.zh-CN.md)

A small spatial world model I build from scratch and train on a laptop, to understand how models like
World Labs' Atlas work. **v5** rebuilds it from zero following the public
[Atlas technical report](https://arxiv.org/abs/2612.12474): everything except the dataset follows the report.

**one long token sequence of posed views → one Transformer (global + local layers, RoPE + RICE) →
FLUX.2 latents, x-prediction flow → hierarchical generation from a KV cache → scale anchors → Atlas-3D depth + Gaussians →
8-step distillation**

Give it one photo of a room it has never seen; it generates the views along a camera path, and every finished view
becomes context for the next ones.

![v5 rollout](assets/v5_rollout.gif)

> [!NOTE]
> This is a personal project for studying the architecture. It is independent and not affiliated with World Labs.
> v5 implements the design described in the Atlas report as I read it; the data and scale are mine.
>
> Everything runs on one laptop (RTX 4060, 8 GB VRAM): procedurally generated rooms, 39.4M parameters, ~9 GPU-hours for
> the four training phases. At this scale the results are limited — unseen areas are invented and often wrong, textures
> drift, and real photos are out of reach. **v5 is more faithful to Atlas, but on this budget it scores lower than v4**
> (see Results). The point is to implement each idea end to end and measure what it contributes.

## Quick start

```bash
git clone https://github.com/lyk555/mini-world-model.git
cd mini-world-model
python -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.venv/Scripts/python -m pip install -r requirements.txt
```

(On Linux / macOS use `.venv/bin/python`.) Needs an NVIDIA GPU with 8 GB.

v5 uses the frozen FLUX.2 autoencoder. Download `config.json` and `diffusion_pytorch_model.safetensors` from the `vae`
folder of [black-forest-labs/FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) (Apache-2.0)
into `runs/flux2_vae/`. Then download the v5 checkpoints from
[Releases](https://github.com/lyk555/mini-world-model/releases): `v5-3d.pt` → `runs/v5_3d/ema.pt` (world model +
Atlas-3D heads) and, optionally, `v5-distill.pt` → `runs/v5_distill/ema.pt` (8-step student).

```bash
.venv/Scripts/python rollout.py --ckpt runs/v5_3d/ema.pt --seed 7 --inputs 1   # 103-frame rollout vs ground truth
.venv/Scripts/python explore.py --ckpt runs/v5_3d/ema.pt                       # walk around with WASD
.venv/Scripts/python explore.py --ckpt runs/v5_distill/ema.pt                  # faster (8 steps), flatter images, no depth
```

`rollout.py` writes a GIF (ground truth | generated), per-frame PSNR, and with the Atlas-3D checkpoint also depth maps
and the Gaussians (`gaussians.npz`). Keys in `explore.py`: **W/S** move · **A/D** turn · **Q/E** strafe · **R/F**
look up/down · **G** ground truth · **N** new room · **P** save `.ply` · **Esc** quit. Interactively one view is generated
at a time: ~2.5 s per step with `v5_3d` (including its depth for the map), ~0.3 s with the distilled student, which has
no depth head (the map then shows nothing useful).

The v4 model (128 px, 3D cache) still works: `explore.py --ckpt runs/latent128_cache/ema.pt`, see
[the v4 section](#earlier-versions-v2v4).

## How v5 works

**Data** (`miniatlas/scene.py`, `miniatlas/data5.py`) — the only part that does not follow Atlas. Random rooms are
ray-cast on the GPU with exact RGB, depth and poses. A camera walks 96 frames through each room; training sequences
are picked as in Atlas: covisibility between frames (depth reprojection), edges where 0 < covisibility ≤ 0.5, and a
random depth-first walk over that graph.

**Latents** (`miniatlas/vae5.py`). The frozen FLUX.2 autoencoder turns a 256×256 image into 16×16×128 (8× down,
2×2 patches folded into channels, normalised with the VAE's batch-norm statistics). One latent pixel is one token,
so a view is 256 tokens.

**One sequence, one Transformer** (`miniatlas/model5.py`). A single-stream DiT with parallel attention/MLP layers,
adaLN modulation, GQA, QK-norm and zero-init; 12 layers of width 512. Global layers attend over the whole sequence,
local layers only within a view; they alternate, and only global layers need a KV cache.

**Camera in attention** (`model5.py`). Each 128-d head is split 28/40/40 for RoPE over (frame, row, column) plus
20 channels of RICE: queries and keys are expressed in the local frame of their pixel's ray, so attention depends only
on relative camera poses. Moving or rotating the whole scene changes the output by 1.1e-6 (relative, fp32;
`outputs/v5_data/checks.py`). A null camera (S = diag(1,1,1,−1)) replaces the pose 10% of the time, which enables
camera CFG (2.5) at sampling.

**Training** (`train5.py`, `miniatlas/flow5.py`). Teacher forcing: the same sequence twice, clean then noisy; the k-th
noisy view sees the k−1 clean views before it and itself, so one forward pass trains every context length.
x-prediction with 1/t² weighting, shifted logit-normal noise levels, t = 1 with p = 0.1. Four phases as in the report:
single images (3k steps) → 16 views (20k) → + scale anchors (8k) → 32 views with LR decay (5k).

**Inference** (`miniatlas/world5.py`). Every finished view is written once into the KV cache; a new view reads it and
never recomputes the past. Cached and training-time predictions agree to 7.1e-7. The default order is hierarchical:
about every 8th frame is a keyframe, generated first in bit-reversal order; then the segments between keyframes are
filled in parallel, each seeing all keyframes and its own earlier views.

**Scale anchors** (`data5.py`, `model5.py`). One photo can't tell a small near room from a big far one. Up to 16
pixels of an input become extra tokens carrying their ray and log depth; scenes are rescaled by 2^U(−3,3) in training
so the model must read the scale from the anchors.

**Atlas-3D** (`miniatlas/atlas3d.py`, `train3d.py`). Post-training adds depth tokens after the image tokens; heads read
log-depth, a confidence and per-pixel Gaussian parameters, which a small differentiable splatting renderer
(`miniatlas/splat.py`, my own, not gsplat) turns into images. Trained with scheduled sampling on its own depth and a
rendering loss on held-out views.

**Distillation** (`distill5.py`). DMD with self-generated rollouts: the student generates sequences with an 8-step
sampler from its own history; a frozen teacher (with CFG) and a critic tell it where it differs. No adversarial head.

## Results

Same test as before: 1 or 3 photos of a room the model has never seen, then 103 generated frames along a fixed path —
spin 360°, walk 40 steps, walk back — each compared with the true render. 6 rooms; PSNR at 128×128 for all versions.

<p align="center"><img src="assets/phase_psnr.png" width="900"></p>

v5 is 2–4 dB below v4. My reading: v4 has an explicit 3D cache that reprojects what was already seen, a strong
geometric shortcut; v5, like Atlas, keeps memory only in attention, and with 39M parameters and synthetic data it
doesn't recall rooms that precisely. v5 colours are also over-saturated (mean saturation 0.45–0.52 vs 0.40 for the
truth), likely from camera CFG 2.5.

<p align="center"><img src="assets/v5_ablation.png" width="900"><br>
<sub>Left: the Atlas design choices do help. Generating in hierarchical order beats a sliding window (24 views, in
order) by 2.5 dB on the walk back; scale anchors help most on the walk. Right: v5 after each training phase.</sub></p>

<p align="center"><img src="assets/v5_context.png" width="900"><br>
<sub>More context, better views: PSNR of the k-th view given the true previous views (end-of-training previews).</sub></p>

<p align="center"><img src="assets/v5_latency.png" width="900"><br>
<sub>Time per view (50 steps × 2 for CFG). With the KV cache it stays ~2.3 s; recomputing 31 context views takes 70 s
(29.9×).</sub></p>

**Atlas-3D** (6 rooms, 1 photo): depth from the generated views has AbsRel 0.39 (δ<1.25: 45%) against the true room, and Gaussians built from every 4th view reach 12.2 dB at the views left out (14.4 dB against the generated views themselves). Much of that is the generator's error: run on the true views, the same head gives AbsRel 0.29 (δ<1.25: 53%) and 17.5 dB — still a rough 3D head. (The 3D post-training previews, ~0.05 AbsRel, use true depth as context and are optimistic.)

**Distillation**: 0.82 s → 0.11 s per view. PSNR goes *up* (1 photo 13.0 → 14.2 dB, 3 photos 14.3 → 16.1 dB), but
the student's images are flatter and greyer (saturation 0.34–0.36). PSNR rewards that averaged look, so this is not
better image quality.

<p align="center"><img src="assets/v5_training.png" width="900"><br>
<sub>Training loss through the four phases and preview PSNR on fixed held-out sequences; 8.6 h in total.</sub></p>

All numbers: `outputs/v5_data/summary.json`, `outputs/evals/*/psnr.json`, `outputs/evals/timing.json`.
With one photo most of the room is unseen, and PSNR also counts plausible inventions as errors.

## Train from scratch

All times on an RTX 4060 Laptop (8 GB).

```bash
bash run_v5_phases.sh    # four phases -> runs/v5_p0, v5_p1, v5_p2, v5 (~9 h); resumable
bash run_v5_post.sh      # evaluations, Atlas-3D (~1 h), distillation (~2.5 h), their evaluations
```

8 GB is tight. The scripts cap the allocator at 87% of VRAM (`MWM_MEM_FRAC`): past physical memory, Windows silently
spills into shared memory and steps get ~10× slower. Phase 2 uses gradient accumulation (`MWM_ACCUM=2`), phase 3 and
the post-training use activation checkpointing (`MWM_CKPT=1`), and rollouts denoise at most 4 segments at once
(`MWM_PAR`).

## Differences from Atlas

| | mini-world-model v5 | Atlas |
|---|---|---|
| Data | procedural rooms, exact depth and poses | large-scale real video, scans, poses |
| Scale | 39.4M params, 256×256, ~9 GPU-hours | billions of params, up to 1440p |
| Autoencoder | FLUX.2 (frozen) | FLUX.2 |
| Architecture, RoPE + RICE, teacher forcing, phases | as in the report, smaller | — |
| Gaussian renderer | own minimal splatting code | — |
| Losses | flow loss only; no perceptual loss | — |
| Distillation | DMD without the adversarial head | DMD + adversarial |

## Limitations

- Synthetic rooms only; real photos don't work.
- Unseen areas are invented, often wrongly, and errors propagate through the sequence; 1-photo PSNR is ~13 dB.
- Depth and Gaussians inherit the generator's mistakes (see the Atlas-3D numbers).
- The distilled student is fast but visibly flatter.
- 6 evaluation rooms: read the plots as trends.

## Earlier versions (v2–v4)

v2–v4 are a different design I made before the Atlas report was public: 128×128 RGB-D latents from a small
autoencoder, Plücker ray maps as input channels, a multi-view DiT with up to 4 retrieved context views, and (v4) an
explicit point-cloud 3D cache splatted into the target view. Their code (`miniatlas/model.py`, `world.py`, `cache.py`,
`train.py`) and the v4 demo remain in the repo.

![v4 demo](assets/demo_en.gif)

<p align="center"><img src="assets/rollout_psnr.png" width="900"></p>

```bash
.venv/Scripts/python train_ae.py --out runs/ae128 --res 128 --steps 8000
.venv/Scripts/python train.py --out runs/latent128 --ae runs/ae128/ae.pt --steps 30000
.venv/Scripts/python train.py --out runs/latent128_cache --ae runs/ae128/ae.pt \
    --init runs/latent128/latest.pt --cache_extra 4 --bs 16 --steps 15000 --lr 1e-4 --warmup 200
```

## References

- World Labs, *Atlas* technical report — [arXiv:2612.12474](https://arxiv.org/abs/2612.12474) (this is not an official implementation)
- Black Forest Labs, *FLUX.2* — [autoencoder weights](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)
- Peebles & Xie, *DiT* — [arXiv:2212.09748](https://arxiv.org/abs/2212.09748)
- Liu et al., *Rectified Flow* — [arXiv:2209.03003](https://arxiv.org/abs/2209.03003)
- Esser et al., *SD3* — [arXiv:2403.03206](https://arxiv.org/abs/2403.03206)
- Kerbl et al., *3D Gaussian Splatting* — [arXiv:2308.04079](https://arxiv.org/abs/2308.04079)
- Yin et al., *DMD* — [arXiv:2311.18828](https://arxiv.org/abs/2311.18828); *DMD2* — [arXiv:2405.14867](https://arxiv.org/abs/2405.14867)
- Chen et al., *Diffusion Forcing* — [arXiv:2407.01392](https://arxiv.org/abs/2407.01392)
- Ren et al., *GEN3C* — [arXiv:2503.03751](https://arxiv.org/abs/2503.03751) (the v4 3D cache)

## License

[MIT](LICENSE). The FLUX.2 autoencoder weights are Apache-2.0 and are not redistributed here.
