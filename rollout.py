"""Offline demo: show the model a few photos of an unseen room, let it explore along a
camera trajectory (spin in place, walk around, walk back) and compare against ground truth.

Outputs (in --out):
  rollout.gif      ground truth | generated RGB | generated depth, frame by frame
  generated.ply    point cloud fused from the generated views (the model's 3D world)
  groundtruth.ply  the same fusion from ground-truth renders, for comparison
  metrics.txt      PSNR per trajectory phase
  psnr.json        PSNR of every frame, timing.json  generation latency
  frames.npz       every generated and true view (RGB + depth), all camera poses, the order
                   the frames were generated in and which memory views each one attended to

    python rollout.py --ckpt runs/main/ema.pt --seed 3 --inputs 1
    python rollout.py --ckpt runs/v5/ema.pt --seed 3                  # v5: hierarchical rollout (Atlas)
    python rollout.py --ckpt runs/v5/ema.pt --seed 3 --order window   # v5: sequential sliding window

v5 is scored at the same 128 x 128 as v2-v4 (its 256 x 256 views are downsampled for the
PSNR); frames.npz keeps the full-resolution views.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
from PIL import Image, ImageDraw

from miniatlas.camera import look_c2w
from miniatlas.data import encode_views
from miniatlas.scene import render, sample_positions, sample_scenes, valid_positions
from miniatlas.world import SpatialMemory, generate_view, load_model, save_ply, to_model_space


def to_u8(x):
    return ((x.float().clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).cpu().numpy()


def make_trajectory(scn, pos, yaw, walk=40, step=0.3):
    """Spin 360 degrees, walk forward (turning away from walls), then walk back."""
    poses = [(pos.clone(), yaw + i * math.radians(15), "spin") for i in range(24)]
    p, y, path = pos.clone(), yaw, []
    for _ in range(walk):
        for _turn in range(12):
            q = p + step * torch.tensor([math.sin(y), 0.0, math.cos(y)], device=p.device)
            if valid_positions(scn, q[None, None], margin=0.45)[0, 0]:
                break
            y += math.radians(35)
        else:
            q = p
        p = q
        path.append((p.clone(), y))
        poses.append((p.clone(), y, "walk"))
    for p, y in reversed(path[:-1]):
        poses.append((p, y + math.pi, "return"))
    return poses


def input_cameras(scn, start, yaw0, n, dev):
    """The photos given to the model: the start of the path, plus n - 1 random views of the room."""
    cams = [look_c2w(start, torch.tensor(yaw0, device=dev), torch.tensor(0.0, device=dev))]
    if n > 1:
        for p in sample_positions(scn, n - 1)[0]:
            cams.append(look_c2w(p, torch.rand((), device=dev) * 2 * math.pi, torch.tensor(0.0, device=dev)))
    return cams


# best first
DEFAULT_CKPTS = ["runs/v5/ema.pt", "runs/latent128_cache/ema.pt", "runs/latent128/ema.pt", "runs/main/ema.pt"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=next(p for p in DEFAULT_CKPTS if os.path.exists(p)),
                    help="defaults to the best trained model available")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--inputs", type=int, default=1, help="number of real photos given to the model")
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--steps", type=int, default=None, help="diffusion sampling steps (default 25, v5: 50)")
    ap.add_argument("--cfg", type=float, default=None, help="guidance scale (default 1.5, v5: 2.5)")
    ap.add_argument("--tau", type=float, default=0.05, help="noise level assigned to generated context frames")
    ap.add_argument("--order", choices=["hierarchical", "window"], default="hierarchical", help="v5 rollout")
    ap.add_argument("--key", type=int, default=8, help="v5: keyframe spacing of the hierarchical rollout")
    ap.add_argument("--W", type=int, default=24, help="v5: views in the sliding window")
    ap.add_argument("--no-anchors", action="store_true", help="v5: no scale anchors")
    ap.add_argument("--walk", type=int, default=40)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or f"outputs/rollout_seed{args.seed}_in{args.inputs}"
    os.makedirs(out, exist_ok=True)
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("MWM_MEM_FRAC", "0.87")))

    model = load_model(args.ckpt, dev)
    torch.manual_seed(args.seed)
    scn = sample_scenes(1, dev)
    start = sample_positions(scn, 1)[0, 0]
    start[1] = 1.5
    yaw0 = (torch.rand(()).item() * 2 - 1) * math.pi
    if model.arch == "v5":
        return run_v5(args, model, out, dev, scn, start, yaw0)
    args.steps = args.steps or 25
    args.cfg = args.cfg or 1.5

    res = model.image_res

    def gt_view(c2w):
        rgb, z = render(scn, c2w[None, None], res, res)
        return encode_views(rgb, z)[0, 0]

    mem, gt_mem = SpatialMemory(res), SpatialMemory(res)
    inputs = input_cameras(scn, start, yaw0, args.inputs, dev)
    for c2w in inputs:
        x = gt_view(c2w)
        mem.add(x, c2w, to_model_space(model, x), real=True)

    traj = make_trajectory(scn, start, yaw0, walk=args.walk)
    order = list(range(len(traj)))
    frames, vals, secs = [None] * len(traj), [None] * len(traj), []
    rec = dict(gen=[None] * len(traj), gt=[None] * len(traj), c2w=[None] * len(traj), ctx=[None] * len(traj))
    n_in = len(inputs)
    for n, i in enumerate(order):
        p, y, phase = traj[i]
        c2w = look_c2w(p, torch.tensor(y, device=dev), torch.tensor(0.0, device=dev))
        torch.cuda.synchronize()
        t0 = time.time()
        x, lat, idx = generate_view(model, mem, c2w, K=args.K, steps=args.steps, cfg=args.cfg,
                                     tau_gen=args.tau, seed=i)
        mem.add(x, c2w, lat)
        torch.cuda.synchronize()
        secs.append(time.time() - t0)
        gt = gt_view(c2w)
        gt_mem.add(gt, c2w, None, real=True)
        mse = ((x[:3] - gt[:3]) / 2).pow(2).mean().item()
        vals[i] = 10 * math.log10(1 / max(mse, 1e-10))
        rec["gen"][i], rec["gt"][i], rec["c2w"][i] = to_u8(x), to_u8(gt), c2w.cpu().numpy()
        # context as trajectory frame numbers; inputs are -1, -2, ... (memory slot j = input j, then
        # generated frames in generation order)
        rec["ctx"][i] = [order[j - n_in] if j >= n_in else -1 - j for j in idx]
        tile = np.concatenate([to_u8(gt[:3]), to_u8(x[:3]), to_u8(x[3:].expand(3, -1, -1))], 1)
        up = max(1, 256 // res)
        img = Image.fromarray(tile).resize((tile.shape[1] * up, tile.shape[0] * up), Image.NEAREST)
        canvas = Image.new("RGB", (img.width, img.height + 22), (20, 20, 20))
        canvas.paste(img, (0, 22))
        ImageDraw.Draw(canvas).text(
            (6, 5), f"ground truth | generated ({phase} {i + 1}/{len(traj)}, ctx={idx}) | generated depth",
            fill=(230, 230, 230))
        frames[i] = canvas
        print(f"{n + 1:3d}/{len(traj)} frame {i:3d} {phase:6s} psnr {vals[i]:.2f}", flush=True)
    psnr = {}
    for (_, _, phase), v in zip(traj, vals):
        psnr.setdefault(phase, []).append(v)

    frames[0].save(os.path.join(out, "rollout.gif"), save_all=True, append_images=frames[1:],
                   duration=110, loop=0)
    save_ply(os.path.join(out, "generated.ply"), *mem.point_cloud())
    save_ply(os.path.join(out, "groundtruth.ply"), *gt_mem.point_cloud())
    with open(os.path.join(out, "psnr.json"), "w") as f:   # per-frame PSNR, in trajectory order
        json.dump([{"phase": ph, "psnr": v} for ph, vs in psnr.items() for v in vs], f)
    with open(os.path.join(out, "metrics.txt"), "w") as f:
        for ph, v in psnr.items():
            line = f"{ph:6s} PSNR {np.mean(v):.2f} dB over {len(v)} frames"
            print(line)
            f.write(line + "\n")
    W = max(len(c) for c in rec["ctx"])
    np.savez_compressed(
        os.path.join(out, "frames.npz"), gen=np.stack(rec["gen"]), gt=np.stack(rec["gt"]),
        c2w=np.stack(rec["c2w"]), order=np.array(order), phase=np.array([ph for _, _, ph in traj]),
        ctx=np.array([c + [-999] * (W - len(c)) for c in rec["ctx"]]),      # -999 = empty slot
        inputs=np.stack([to_u8(mem.x[j]) for j in range(n_in)]),
        inputs_c2w=np.stack([c.cpu().numpy() for c in inputs]), psnr=np.array(vals))
    ms = 1000 * float(np.median(secs))
    with open(os.path.join(out, "timing.json"), "w") as f:      # generation latency per view
        json.dump(dict(median_ms=round(ms, 1), steps=args.steps, cfg=args.cfg, ckpt=args.ckpt), f)
    print(f"median {ms:.0f} ms per view")
    print("saved to", out)



@torch.no_grad()
def run_v5_3d(model, world, scn, cams, in_rgb, gen, out, every=4):
    """Atlas-3D on a finished rollout: depth for the inputs and every generated view, Gaussians
    from every `every`-th view (and the inputs), rendered at the views left out.
    Writes depth.npz (metres: depth, depth_gt, conf), gaussians.npz (scene units) and depth.json."""
    import torch.nn.functional as F
    from miniatlas.atlas3d import DEPTH_RES, estimate_depth, gaussians
    from miniatlas.splat import render as splat_render
    r = DEPTH_RES
    in_ids = [b for b in world.inputs if b != "anchors"]
    ids = in_ids + [f"v{i}" for i in range(len(cams))]
    lat = torch.stack([world.lat[b] for b in ids])
    c2w = torch.stack([world.units(world.c2w[b]) for b in ids])                 # scene units, as in training
    rgb = F.interpolate(torch.cat([torch.stack(in_rgb), gen]).float(), size=r, mode="area")
    lz, conf, gp = estimate_depth(model, model.head3d, lat, c2w, rgb)
    nI = len(in_ids)
    z = torch.exp(lz[nI:]) / world.scale                                       # metres
    gtz = torch.stack([render(scn, c[None, None], r, r)[1][0, 0] for c in cams])
    rel = ((z - gtz).abs() / gtz.clamp(min=1e-3))
    absrel = rel.mean().item()
    d1 = (torch.maximum(z / gtz.clamp(min=1e-3), gtz / z.clamp(min=1e-3)) < 1.25).float().mean().item()
    keep = list(range(nI)) + [nI + i for i in range(0, len(cams), every)]
    gs = [gaussians(gp[k], lz[k], rgb[k], c2w[k])[:5] for k in keep]
    cat = [torch.cat([g[j] for g in gs]) for j in range(5)]
    held = [i for i in range(len(cams)) if i % every == every // 2]
    vals = []
    for i in held:
        img, _, _ = splat_render(*cat, c2w[nI + i], r, radius=2)
        gt = (render(scn, cams[i][None, None], r, r)[0][0, 0]).clamp(0, 1)
        vals.append(10 * math.log10(1 / max(((img.clamp(0, 1) - gt) ** 2).mean().item(), 1e-10)))
    gen_r = rgb[nI:]                                                             # generated views, 128 px, [-1,1]
    self_c = []                                                                  # Gaussians vs the generated views
    for i in held:
        img, _, _ = splat_render(*cat, c2w[nI + i], r, radius=2)
        self_c.append(10 * math.log10(1 / max(((img.clamp(0, 1) - (gen_r[i] + 1) / 2) ** 2).mean().item(), 1e-10)))
    # the same 3D head on the true views (same cameras): isolates it from the generation errors
    true_hi = torch.stack([render(scn, c[None, None], model.res, model.res)[0][0, 0] for c in cams]).clamp(0, 1)
    lat_t = torch.cat([model.vae.encode(true_hi[k:k + 4] * 2 - 1) for k in range(0, len(cams), 4)])
    rgb_t = torch.cat([rgb[:nI], F.interpolate(true_hi * 2 - 1, size=r, mode="area")])
    lz_t, _, gp_t = estimate_depth(model, model.head3d, torch.cat([lat[:nI], lat_t]), c2w, rgb_t)
    z_t = torch.exp(lz_t[nI:]) / world.scale
    absrel_t = ((z_t - gtz).abs() / gtz.clamp(min=1e-3)).mean().item()
    d1_t = (torch.maximum(z_t / gtz.clamp(min=1e-3), gtz / z_t.clamp(min=1e-3)) < 1.25).float().mean().item()
    gs_t = [gaussians(gp_t[k], lz_t[k], rgb_t[k], c2w[k])[:5] for k in keep]
    cat_t = [torch.cat([g[j] for g in gs_t]) for j in range(5)]
    vals_t = []
    for i in held:
        img, _, _ = splat_render(*cat_t, c2w[nI + i], r, radius=2)
        vals_t.append(10 * math.log10(1 / max(((img.clamp(0, 1) - (rgb_t[nI + i] + 1) / 2) ** 2).mean().item(), 1e-10)))
    np.savez_compressed(os.path.join(out, "depth.npz"), depth=z.cpu().numpy().astype(np.float16),
                        depth_true_views=z_t.cpu().numpy().astype(np.float16),
                        depth_gt=gtz.cpu().numpy().astype(np.float16),
                        conf=conf[nI:].cpu().numpy().astype(np.float16))
    np.savez_compressed(os.path.join(out, "gaussians.npz"), **{k: v.cpu().numpy().astype(np.float16) for k, v in
                                                                zip(["means", "quats", "scales", "opacity", "colors"], cat)},
                        scale=world.scale, origin=world.origin.cpu().numpy())
    res = dict(absrel=absrel, delta1=d1, splat_psnr=float(np.mean(vals)), splat_vs_generated=float(np.mean(self_c)),
               true_views=dict(absrel=absrel_t, delta1=d1_t, splat_psnr=float(np.mean(vals_t))),
               held_out=held, every=every, n_gaussians=int(cat[0].shape[0]))
    json.dump(res, open(os.path.join(out, "depth.json"), "w"), indent=1)
    print(f"3D: depth AbsRel {absrel:.3f}, delta<1.25 {d1:.3f}, splats at held-out views {res['splat_psnr']:.2f} dB "
          f"(vs the generated views {res['splat_vs_generated']:.2f} dB)")
    print(f"3D on the true views: depth AbsRel {absrel_t:.3f}, delta<1.25 {d1_t:.3f}, splats {np.mean(vals_t):.2f} dB")


def run_v5(args, model, out, dev, scn, start, yaw0):
    """v5 rollout: Atlas inference (world5.AtlasWorld). Same rooms, inputs and path as v2-v4."""
    import torch.nn.functional as F
    from miniatlas.world5 import AtlasWorld
    R = model.res
    steps, cfg = args.steps or 50, args.cfg or 2.5
    grid = None
    if model.distilled:                                   # few-step student: 8 steps, guidance baked in
        grid, steps, cfg = model.distilled["grid"], model.distilled["steps"], 1.0
    world = AtlasWorld(model, model.vae, cfg=cfg, steps=steps, grid=grid,
                       anchors=not args.no_anchors and model.phase >= 2)

    def render_view(c2w, res):
        rgb, z = render(scn, c2w[None, None], res, res)
        return rgb[0, 0] * 2 - 1, z[0, 0]

    inputs = input_cameras(scn, start, yaw0, args.inputs, dev)
    in_rgb = []
    for c2w in inputs:
        rgb, z = render_view(c2w, R)
        world.observe(rgb, c2w, depth=z)
        in_rgb.append(rgb)
    traj = make_trajectory(scn, start, yaw0, walk=args.walk)
    cams = [look_c2w(p, torch.tensor(y, device=dev), torch.tensor(0.0, device=dev)) for p, y, _ in traj]
    secs = {}
    order = world.rollout(cams, mode=args.order, every=args.key, W=args.W, seed=args.seed,
                          on_view=lambda i, dt: (secs.__setitem__(i, dt),
                                                 print(f"{len(secs):3d}/{len(cams)} frame {i:3d} {traj[i][2]}",
                                                       flush=True)))
    gen = world.decode([f"v{i}" for i in range(len(cams))])                         # [N,3,R,R]
    gt = torch.stack([render_view(c, R)[0] for c in cams])
    gt128 = torch.stack([render_view(c, 128)[0] for c in cams])
    gen128 = F.interpolate(gen, size=128, mode="area")
    vals = [10 * math.log10(4 / max(((a - b) ** 2).mean().item(), 1e-10)) for a, b in zip(gen128, gt128)]
    vals256 = [10 * math.log10(4 / max(((a - b) ** 2).mean().item(), 1e-10)) for a, b in zip(gen, gt)]
    psnr = {}
    for (_, _, phase), v in zip(traj, vals):
        psnr.setdefault(phase, []).append(v)
    frames = []
    for i in range(len(cams)):
        tile = np.concatenate([to_u8(gt[i]), to_u8(gen[i])], 1)
        canvas = Image.new("RGB", (tile.shape[1], tile.shape[0] + 22), (20, 20, 20))
        canvas.paste(Image.fromarray(tile), (0, 22))
        ImageDraw.Draw(canvas).text((6, 5), f"ground truth | generated ({traj[i][2]} {i + 1}/{len(cams)}, "
                                            f"#{order.index(i) + 1} generated)", fill=(230, 230, 230))
        frames.append(canvas)
    frames[0].save(os.path.join(out, "rollout.gif"), save_all=True, append_images=frames[1:], duration=110, loop=0)
    with open(os.path.join(out, "psnr.json"), "w") as f:
        json.dump([{"phase": ph, "psnr": v} for ph, vs in psnr.items() for v in vs], f)
    with open(os.path.join(out, "metrics.txt"), "w") as f:
        for ph, v in psnr.items():
            line = f"{ph:6s} PSNR {np.mean(v):.2f} dB over {len(v)} frames"
            print(line)
            f.write(line + "\n")
    name = lambda b: -1 - [i for i in world.inputs if i != "anchors"].index(b) if b.startswith("in") else \
        (-100 if b == "anchors" else int(b[1:]))
    ctx = [[name(b) for b in world.ctx_of[f"v{i}"]] for i in range(len(cams))]
    W = max(len(c) for c in ctx)
    np.savez_compressed(
        os.path.join(out, "frames.npz"), gen=np.stack([to_u8(x) for x in gen]), gt=np.stack([to_u8(x) for x in gt]),
        c2w=np.stack([c.cpu().numpy() for c in cams]), order=np.array(order), phase=np.array([ph for _, _, ph in traj]),
        ctx=np.array([c + [-999] * (W - len(c)) for c in ctx]),     # -1.. inputs, -100 anchors, -999 empty
        inputs=np.stack([to_u8(x) for x in in_rgb]), inputs_c2w=np.stack([c.cpu().numpy() for c in inputs]),
        psnr=np.array(vals), psnr256=np.array(vals256),
        anchors_uv=world.anchor_uv.cpu().numpy() if hasattr(world, "anchor_uv") else np.zeros((0, 2)),
        anchors_z=world.anchor_z.cpu().numpy() if hasattr(world, "anchor_z") else np.zeros(0), scale=world.scale)
    if getattr(model, "head3d", None) is not None:
        run_v5_3d(model, world, scn, cams, in_rgb, gen, out)
    ms = 1000 * float(np.median(list(secs.values())))
    with open(os.path.join(out, "timing.json"), "w") as f:
        json.dump(dict(median_ms=round(ms, 1), steps=steps, cfg=cfg, ckpt=args.ckpt, order=args.order,
                       note="views of one segment step are generated together; time is per view"), f)
    print(f"median {ms:.0f} ms per view")
    print("saved to", out)


if __name__ == "__main__":
    main()
