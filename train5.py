"""Train the v5 (Atlas-style) world model in phases, as in the Atlas report (Sec. B.3):

    phase 0  single views                       (Atlas: text-to-image; our rooms have no text)
    phase 1  multi-view sequences, 16 views     camera dropout .1, t = 1 with p = .1
    phase 2  + scale anchors on one view, scene rescaling 2^U(-3,3), anchor dropout .3
    phase 3  32 views, anchors on 1-16 views, learning rate decays linearly to zero

Each phase starts from the previous one (--init). Example:

    python train5.py --phase 0 --out runs/v5_p0
    python train5.py --phase 1 --out runs/v5_p1 --init runs/v5_p0/latest.pt
    python train5.py --phase 2 --out runs/v5_p2 --init runs/v5_p1/latest.pt
    python train5.py --phase 3 --out runs/v5    --init runs/v5_p2/latest.pt

Logs: train.log (same line format as train.py), metrics.jsonl (one line per checkpoint:
teacher-forced PSNR of the k-th view of a sequence, one-shot PSNR from pure noise, GPU hours,
memory), preview_XXXXXX.png (true views / generated views, 3 sequences).
"""
import argparse
import copy
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from miniatlas.data5 import ClipPool
from miniatlas.flow5 import tf_loss, tf_sample
from miniatlas.model5 import Atlas5
from miniatlas.scene import compile_renderer
from miniatlas.vae5 import FluxVAE

PHASES = {   # V, batch, steps, lr, warmup, p(t=1), anchor views (0 = no anchors)
    0: dict(V=1, bs=48, steps=3000, lr=3e-4, warmup=300, p_t1=0.0, anchors=0),
    1: dict(V=16, bs=2, steps=20000, lr=2e-4, warmup=300, p_t1=0.1, anchors=0),
    2: dict(V=16, bs=2, steps=8000, lr=1.5e-4, warmup=300, p_t1=0.1, anchors=1),
    3: dict(V=32, bs=1, steps=5000, lr=1e-4, warmup=200, p_t1=0.1, anchors=16),
}


def to_u8(x):
    return ((x.float().clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).cpu().numpy()


@torch.no_grad()
def preview(model, vae, batch, path):
    """3 sequences: true views (VAE round trip) / generated views, left to right in generation
    order; view k was generated from the k true views to its left. Returns PSNR per position
    and the one-shot (t = 1) PSNR per position, averaged over the sequences."""
    g = torch.Generator("cuda").manual_seed(0)
    B, V = batch["x"].shape[:2]
    sub = lambda i: {k: (v[i:i + 1] if torch.is_tensor(v) else v) for k, v in batch.items()}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = torch.cat([tf_sample(model, sub(i), generator=g) for i in range(B)])
        one = torch.cat([tf_sample(model, sub(i), generator=g, one_shot=True) for i in range(B)])
    gt = vae.decode(batch["x"].flatten(0, 1)).unflatten(0, (B, V))
    pr = vae.decode(pred.flatten(0, 1)).unflatten(0, (B, V))
    on = vae.decode(one.flatten(0, 1)).unflatten(0, (B, V))
    psnr = lambda a: (10 * torch.log10(4 / (gt - a).pow(2).mean((2, 3, 4)).clamp(min=1e-10))).mean(0).tolist()
    small = lambda im: F.interpolate(im, size=128, mode="area")
    rows = []
    for b in range(B):
        for src in (gt, pr):
            rows.append(np.concatenate([to_u8(small(src[b, v][None])[0]) for v in range(V)], 1))
    Image.fromarray(np.concatenate(rows, 0)).save(path)
    return psnr(pr), psnr(on)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, default=1, choices=list(PHASES))
    ap.add_argument("--out", default="runs/v5")
    ap.add_argument("--init", default=None, help="start from another run's latest.pt (the previous phase)")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--bs", type=int, default=None)
    ap.add_argument("--V", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--ema", type=float, default=0.9995)
    ap.add_argument("--every", type=int, default=1000)
    ap.add_argument("--pool", type=int, default=48, help="clips kept in memory")
    ap.add_argument("--uses", type=int, default=48, help="training sequences per clip")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = dict(PHASES[args.phase])
    for k in ("steps", "bs", "V", "lr"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda"
    # Cap the caching allocator below the card: at the cap it frees cached blocks and retries,
    # instead of growing past 8 GB into WDDM shared memory (which made steps ~10x slower).
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("MWM_MEM_FRAC", "0.87")))
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    compile_renderer()
    vae = FluxVAE(device=dev)
    pool = ClipPool(vae, size=args.pool, uses=args.uses, device=dev, rng=rng)
    model = Atlas5().to(dev)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.95), weight_decay=0.01)
    print(f"phase {args.phase} | params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M | "
          f"{cfg['bs']} sequences x {cfg['V']} views per step | {cfg}", flush=True)

    step, hours, prev_hours = 0, 0.0, 0.0
    ckpt_path = os.path.join(args.out, "latest.pt")
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=dev)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step, hours, prev_hours = ck["step"], ck.get("hours", 0.0), ck.get("prev_hours", 0.0)
        print(f"resumed from step {step}", flush=True)
    elif args.init:
        ck = torch.load(args.init, map_location=dev)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        prev_hours = ck.get("prev_hours", 0.0) + ck.get("hours", 0.0)
        print(f"initialised from {args.init} (phase {ck.get('phase')}, step {ck['step']})", flush=True)

    # fixed preview batch: 3 sequences of 16 views (single views in phase 0)
    st = random.getstate()
    prng = random.Random(1234)
    old, pool.rng = pool.rng, prng
    Vp = 16 if cfg["V"] > 1 else 1
    fixed = pool.batch(3 if Vp > 1 else 8, Vp, phase=args.phase, p_cam_drop=0.0, p_anchor_drop=0.0,
                       max_anchor_views=1)
    pool.rng = old
    random.setstate(st)

    train_model = model if args.no_compile else torch.compile(model)

    def lr_at(s):
        if s < cfg["warmup"]:
            return cfg["lr"] * (s + 1) / cfg["warmup"]
        if args.phase == 3:                                  # linear decay to zero at the very end
            return cfg["lr"] * (1 - (s - cfg["warmup"]) / max(1, cfg["steps"] - cfg["warmup"]))
        return cfg["lr"]

    accum = max(1, min(cfg["bs"], int(os.environ.get("MWM_ACCUM", "1"))))
    t0, t_run, acc = time.time(), time.time(), 0.0
    while step < cfg["steps"]:
        for gp in opt.param_groups:
            gp["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for _ in range(accum):         # gradient accumulation: same batch, less activation memory
            batch = pool.batch(cfg["bs"] // accum, cfg["V"], phase=args.phase, max_anchor_views=max(1, cfg["anchors"]))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = tf_loss(train_model, batch, p_t1=cfg["p_t1"]) / accum
            loss.backward()
            tot += loss.item()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            d = min(args.ema, (1 + step) / (10 + step))
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - d)
        step += 1
        acc += tot
        if step % 50 == 0:
            dt = time.time() - t0
            print(f"step {step:6d} | loss {acc / 50:.4f} | gn {gn:.2f} | lr {lr_at(step):.2e} | {50 / dt:.2f} it/s",
                  flush=True)
            t0, acc = time.time(), 0.0
            torch.cuda.empty_cache()   # WDDM spills fragmented blocks to shared memory: ~10x slower
        if step % args.every == 0 or step == cfg["steps"]:
            hours += (time.time() - t_run) / 3600
            psnr, psnr1 = preview(ema, vae, fixed, os.path.join(args.out, f"preview_{step:06d}.png"))
            t_run = time.time()
            with open(os.path.join(args.out, "metrics.jsonl"), "a") as f:
                f.write(json.dumps(dict(phase=args.phase, step=step, hours=round(hours, 3),
                                        total_hours=round(prev_hours + hours, 3),
                                        psnr_by_context=[round(p, 2) for p in psnr],
                                        psnr_t1_by_context=[round(p, 2) for p in psnr1],
                                        gpu_mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))) + "\n")
            ck = dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step,
                      phase=args.phase, hours=hours, prev_hours=prev_hours, config=model.config)
            torch.save(ck, ckpt_path + ".tmp")
            os.replace(ckpt_path + ".tmp", ckpt_path)
            torch.save(dict(ema=ema.state_dict(), config=model.config, step=step, phase=args.phase, arch="v5",
                            V=cfg["V"], vae="runs/flux2_vae"), os.path.join(args.out, "ema.pt"))
            print(f"saved checkpoint at step {step} | psnr by context: " + " ".join(f"{p:.1f}" for p in psnr)
                  + " | one-shot: " + " ".join(f"{p:.1f}" for p in psnr1), flush=True)
            del ck
            torch.cuda.empty_cache()
            t0 = time.time()


if __name__ == "__main__":
    main()
