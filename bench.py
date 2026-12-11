"""Latency of generating one view with v5, with and without the KV cache, and of v4.

With the cache, the context views were encoded once when they were generated and denoising
only runs the new view's 256 tokens. Without it (as for a bidirectional model), the context
has to go through the network again at every denoising step. Writes outputs/evals/timing.json.

    python bench.py --ckpt runs/v5/ema.pt
"""
import argparse
import json
import os
import time

import torch

from miniatlas.camera import look_c2w
from miniatlas.world import load_model


def timed(fn, reps=3):
    fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / reps * 1000


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/v5/ema.pt")
    ap.add_argument("--v4", default="runs/latent128_cache/ema.pt")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--out", default="outputs/evals/timing.json")
    args = ap.parse_args()
    dev = "cuda"
    m = load_model(args.ckpt, dev)
    g, C = m.g, m.z_ch
    cam = torch.ones(1, dtype=torch.bool, device=dev)
    res = dict(steps=args.steps, guidance="camera CFG (2 forward passes per step)", per_view_ms={})
    for W in (1, 2, 4, 8, 16, 31):
        x = torch.randn(W, C, g, g, device=dev)
        c2w = look_c2w(torch.rand(W, 3, device=dev), torch.rand(W, device=dev) * 6, torch.zeros(W, device=dev))
        tgt = look_c2w(torch.rand(1, 3, device=dev), torch.rand(1, device=dev), torch.zeros(1, device=dev))
        z = torch.randn(1, C, g, g, device=dev)
        t = torch.full((1,), 0.5, device=dev)

        def encode_ctx():
            kv = []
            for i in range(W):
                ctx = None if not kv else [tuple(torch.cat([b[l][j] for b in kv], 2) for j in (0, 1)) for l in range(len(kv[0]))]
                kv.append(m.encode_view(x[i:i + 1], c2w[i:i + 1], cam, ctx))
            return [tuple(torch.cat([b[l][j] for b in kv], 2) for j in (0, 1)) for l in range(len(kv[0]))]

        with torch.autocast("cuda", dtype=torch.bfloat16):
            ctx = encode_ctx()
            step_kv = timed(lambda: (m.denoise(z, t, tgt, cam, ctx), m.denoise(z, t, tgt, ~cam, ctx)))
            step_no = timed(lambda: (m.denoise(z, t, tgt, cam, encode_ctx()), m.denoise(z, t, tgt, ~cam, encode_ctx())))
            commit = timed(lambda: m.encode_view(z, tgt, cam, ctx))
        res["per_view_ms"][W] = dict(kv_cache=round(step_kv * args.steps + 2 * commit, 1),
                                     no_cache=round(step_no * args.steps, 1))
        print(f"context {W:2d} views: KV cache {step_kv * args.steps:7.0f} ms/view | "
              f"recompute context {step_no * args.steps:8.0f} ms/view", flush=True)
    if os.path.exists(args.v4):
        from miniatlas.world import SpatialMemory, generate_view
        from miniatlas.data import encode_views
        from miniatlas.scene import render, sample_scenes
        v4 = load_model(args.v4, dev)
        scn = sample_scenes(1, dev)
        mem = SpatialMemory(v4.image_res)
        for i in range(4):
            c = look_c2w(torch.tensor([0.2 * i, 1.5, 0.0], device=dev), torch.tensor(0.3 * i, device=dev), torch.tensor(0.0, device=dev))
            rgb, zz = render(scn, c[None, None], v4.image_res, v4.image_res)
            xv = encode_views(rgb, zz)[0, 0]
            from miniatlas.world import to_model_space
            mem.add(xv, c, to_model_space(v4, xv), real=True)
        c = look_c2w(torch.tensor([0.5, 1.5, 0.3], device=dev), torch.tensor(0.5, device=dev), torch.tensor(0.0, device=dev))
        res["v4_ms_per_view"] = round(timed(lambda: generate_view(v4, mem, c, K=4, steps=25, cfg=1.5)), 1)
        print(f"v4 (4 retrieved views, 25 steps, CFG): {res['v4_ms_per_view']:.0f} ms/view")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
