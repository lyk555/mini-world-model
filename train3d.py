"""Atlas-3D post-training (report Sec. 3.3, G.1.4): depth maps and Gaussian splats from v5.

    python train3d.py --init runs/v5/latest.pt --out runs/v5_3d

Stages (by step): 1) depth estimation with teacher forcing; 2) + two-pass scheduled sampling
(the clean depth context of each view is replaced by the model's own prediction with p = .5);
3) + the Gaussian rendering loss. Throughout, 20% of the steps are view-synthesis batches so
the backbone keeps generating views. The backbone starts from v5, the heads from scratch.
Writes ema.pt with the backbone ("ema") and the heads ("head3d"); rollout.py then also
outputs depth, a point cloud and Gaussians for the generated views.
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

from miniatlas.atlas3d import DEPTH_RES, Head3D, depth_forward, depth_loss, gaussians, render_loss, scale_reg
from miniatlas.data5 import ClipPool
from miniatlas.flow5 import tf_loss
from miniatlas.model5 import Atlas5
from miniatlas.scene import compile_renderer, render
from miniatlas.splat import render as splat_render
from miniatlas.vae5 import FluxVAE


def to_u8(x):
    return ((x.float().clamp(0, 1)) * 255).byte().permute(1, 2, 0).cpu().numpy()


def depth_img(lz, lo=-1.5, hi=2.5):
    d = ((lz - lo) / (hi - lo)).clamp(0, 1)
    return to_u8(d[None].expand(3, -1, -1))


@torch.no_grad()
def views_for(src, frames, res):
    """Render RGB [N,3,res,res] in [0,1] of clip frames and their cameras in sequence units."""
    clip = src["clip"]
    c2w_m = clip["c2w"][frames]
    rgb, _ = render(clip["scene"], c2w_m[None], res, res)
    c2w = c2w_m.clone()
    c2w[:, :3, 3] = (c2w[:, :3, 3] - src["center"]) * src["scale"]
    return rgb[0], c2w


def held_out(src, n, rng):
    """n clip frames that overlap the sequence but are not in it."""
    C, sel = src["clip"]["C"], src["sel"].tolist()
    cand = [j for j in range(C.shape[0]) if j not in sel and C[sel, j].max() > 0.2]
    return rng.sample(cand, min(n, len(cand))) if cand else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="runs/v5/latest.pt")
    ap.add_argument("--out", default="runs/v5_3d")
    ap.add_argument("--steps", type=int, default=7000)
    ap.add_argument("--ss_from", type=int, default=2500, help="scheduled sampling from this step")
    ap.add_argument("--gs_from", type=int, default=4000, help="Gaussian loss from this step")
    ap.add_argument("--V", type=int, default=8)
    ap.add_argument("--gs_views", type=int, default=4, help="views whose Gaussians are rendered")
    ap.add_argument("--lr_backbone", type=float, default=5e-5)
    ap.add_argument("--lr_heads", type=float, default=3e-4)
    ap.add_argument("--p_view", type=float, default=0.2, help="fraction of view-synthesis batches")
    ap.add_argument("--every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda"
    # Cap the caching allocator below the card: at the cap it frees cached blocks and retries,
    # instead of growing past 8 GB into WDDM shared memory (which made steps ~10x slower).
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("MWM_MEM_FRAC", "0.87")))
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    compile_renderer()
    vae = FluxVAE(device=dev)
    pool = ClipPool(vae, size=32, uses=48, device=dev, rng=rng)

    ck = torch.load(args.init, map_location=dev)
    model = Atlas5(**ck["config"]).to(dev)
    model.load_state_dict(ck["ema"])                     # start from the EMA weights of v5
    head = Head3D(dim=model.dim, g=model.g, res=DEPTH_RES).to(dev)
    ema_m, ema_h = copy.deepcopy(model).eval().requires_grad_(False), copy.deepcopy(head).eval().requires_grad_(False)
    opt = torch.optim.AdamW([dict(params=model.parameters(), lr=args.lr_backbone),
                             dict(params=head.parameters(), lr=args.lr_heads)], betas=(0.9, 0.95), weight_decay=0.01)
    print(f"Atlas-3D post-training from {args.init} (phase {ck.get('phase')}, step {ck['step']}) | "
          f"head params {sum(p.numel() for p in head.parameters()) / 1e6:.2f}M", flush=True)
    step = 0
    last = os.path.join(args.out, "latest.pt")
    if os.path.exists(last):
        st = torch.load(last, map_location=dev)
        model.load_state_dict(st["model"]); head.load_state_dict(st["head"])
        ema_m.load_state_dict(st["ema"]); ema_h.load_state_dict(st["ema_head"]); opt.load_state_dict(st["opt"])
        step = st["step"]
        print(f"resumed from step {step}", flush=True)

    fixed = pool.batch(1, args.V, phase=1, p_cam_drop=0.0)       # preview sequence
    f_rgb, _ = views_for(fixed["src"][0], fixed["src"][0]["sel"], DEPTH_RES)

    t0, acc, n_acc, t_start = time.time(), {}, 0, time.time()
    while step < args.steps:
        warm = min(1.0, (step + 1) / 200)
        view_step = rng.random() < args.p_view
        for gi, g in enumerate(opt.param_groups):
            base = (args.lr_backbone * (0.4 if view_step else 1.0)) if gi == 0 else args.lr_heads
            g["lr"] = base * warm
        logs = {}
        if view_step:                                            # keep view synthesis
            b = pool.batch(1, 16, phase=2, max_anchor_views=1)      # one sequence: fits next to the 3D batch in 8 GB
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = tf_loss(model, b)
            logs["view"] = loss.item()
        else:
            b = pool.batch(1, args.V, phase=1, p_cam_drop=0.0)
            src = b["src"][0]
            rgb, _ = views_for(src, src["sel"], DEPTH_RES)
            gt = torch.log(b["depth"].clamp(min=1e-3))          # [1,V,128,128] scene units
            ctx = gt
            if step >= args.ss_from:                            # two-pass scheduled sampling
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    pred0, _, _ = depth_forward(model, head, b["x"], b["c2w"], gt, rgb[None] * 2 - 1)
                swap = (torch.rand(1, args.V, 1, 1, device=dev) < 0.5)
                ctx = torch.where(swap, pred0.float(), gt)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lz, conf, gp = depth_forward(model, head, b["x"], b["c2w"], ctx, rgb[None] * 2 - 1)
            loss = depth_loss(lz.float(), conf.float(), gt)
            logs["depth"] = loss.item()
            logs["absrel"] = ((lz.float().exp() - gt.exp()).abs() / gt.exp()).mean().item()
            if step >= args.gs_from:
                ids = rng.sample(range(args.V), args.gs_views)
                gs = [gaussians(gp[0, i].float(), lz[0, i].float(), rgb[i] * 2 - 1, b["c2w"][0, i]) for i in ids]
                cat = [torch.cat([g[k] for g in gs]) for k in range(5)]
                ho = held_out(src, 3, rng)
                targets = [(b["c2w"][0, i], rgb[i]) for i in rng.sample(ids, 1)]
                if ho:
                    hrgb, hc2w = views_for(src, torch.tensor(ho, device=dev), DEPTH_RES)
                    targets += list(zip(hc2w, hrgb))
                lr_ = render_loss(cat, targets, DEPTH_RES)
                lreg = scale_reg(torch.cat([g[5].flatten() for g in gs]))
                lvol = torch.cat([g[2].prod(-1) for g in gs]).mean() * 1e3
                loss = loss + lr_ + 0.1 * lreg + 0.01 * lvol
                logs["render"] = lr_.item()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1.0)
        opt.step()
        with torch.no_grad():
            d = min(0.9998, (1 + step) / (10 + step))
            torch._foreach_lerp_(list(ema_m.parameters()), list(model.parameters()), 1 - d)
            torch._foreach_lerp_(list(ema_h.parameters()), list(head.parameters()), 1 - d)
        step += 1
        for k, v in logs.items():
            acc.setdefault(k, []).append(v)
        if step % 50 == 0:
            msg = " | ".join(f"{k} {np.mean(v):.4f}" for k, v in acc.items())
            print(f"step {step:6d} | {msg} | gn {gn:.2f} | {50 / (time.time() - t0):.2f} it/s", flush=True)
            t0, acc = time.time(), {}
        if step % args.every == 0 or step == args.steps:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                lz, conf, gp = depth_forward(ema_m, ema_h, fixed["x"], fixed["c2w"],
                                             torch.log(fixed["depth"].clamp(min=1e-3)), f_rgb[None] * 2 - 1)
            gtz = torch.log(fixed["depth"][0].clamp(min=1e-3))
            absrel = ((lz[0].float().exp() - gtz.exp()).abs() / gtz.exp()).mean().item()
            rows = [np.concatenate([to_u8(f_rgb[i]) for i in range(args.V)], 1),
                    np.concatenate([depth_img(gtz[i]) for i in range(args.V)], 1),
                    np.concatenate([depth_img(lz[0, i].float()) for i in range(args.V)], 1)]
            psnr_gs = None
            if step >= args.gs_from:
                with torch.no_grad():
                    gs = [gaussians(gp[0, i].float(), lz[0, i].float(), f_rgb[i] * 2 - 1, fixed["c2w"][0, i])
                          for i in range(0, args.V, 2)]
                    cat = [torch.cat([g[k] for g in gs]) for k in range(5)]
                    rend = [splat_render(*cat, fixed["c2w"][0, i], DEPTH_RES, radius=2)[0] for i in range(args.V)]
                rows.append(np.concatenate([to_u8(r) for r in rend], 1))
                odd = [i for i in range(1, args.V, 2)]                     # views whose Gaussians were not used
                psnr_gs = float(np.mean([10 * math.log10(1 / max(((rend[i] - f_rgb[i]) ** 2).mean().item(), 1e-10))
                                         for i in odd]))
            Image.fromarray(np.concatenate(rows, 0)).save(os.path.join(args.out, f"preview_{step:06d}.png"))
            with open(os.path.join(args.out, "metrics.jsonl"), "a") as f:
                f.write(json.dumps(dict(step=step, hours=round((time.time() - t_start) / 3600, 3), absrel=round(absrel, 4),
                                        psnr_gaussians_heldout=None if psnr_gs is None else round(psnr_gs, 2))) + "\n")
            torch.save(dict(model=model.state_dict(), head=head.state_dict(), ema=ema_m.state_dict(),
                            ema_head=ema_h.state_dict(), opt=opt.state_dict(), step=step), last + ".tmp")
            os.replace(last + ".tmp", last)
            torch.save(dict(ema=ema_m.state_dict(), config=ema_m.config, head3d=ema_h.state_dict(),
                            head3d_config=dict(dim=model.dim, g=model.g, res=DEPTH_RES), step=ck["step"], phase=ck.get("phase", 3),
                            arch="v5", V=32, vae="runs/flux2_vae", post3d_steps=step),
                       os.path.join(args.out, "ema.pt"))
            print(f"saved checkpoint at step {step} | preview AbsRel {absrel:.4f}"
                  + ("" if psnr_gs is None else f" | Gaussians on held-out views {psnr_gs:.2f} dB"), flush=True)
            torch.cuda.empty_cache()
            t0 = time.time()


if __name__ == "__main__":
    main()
