"""Few-step distillation of v5, after the Atlas report (Sec. B.5): self-gradient forcing with
distribution matching distillation (DMD).

Three copies of v5: a frozen teacher, a critic and the student, all block-causal.

Each training step
  1. Rollout (no gradients). The student generates a sequence autoregressively with an
     eight-step consistency sampler: at step i it predicts the clean view and re-noises it to
     the next noise level with fresh noise. One exit step k ~ U{1..8} is drawn per update and
     shared by all views; after k steps a view jumps to its clean estimate. We record the
     generated views and the noisy input of each exit jump. The first views of the sequence
     are real conditioning views (inputs), the rest are generated.
  2. Replay (with gradients). The student's forward pass is recomputed over the recorded
     sequence in parallel (teacher forcing layout): its predictions for the exit inputs,
     with the generated history as context. Gradients flow through the recomputed keys and
     values of the context but not into the recorded latents.
  3. DMD. The replayed predictions are re-noised to a random level; the teacher (camera
     guidance 2.5, baked into the student) and the critic denoise them given the same
     history; the student moves along (critic - teacher).
  4. The critic is trained every step with the denoising loss on the student's views; the
     student every fifth step. Rollouts grow from 8 to 16 to 24 generated views.

Not included (laptop scale): the adversarial head on the critic.

    python distill5.py --init runs/v5/latest.pt --out runs/v5_distill
"""
import argparse
import copy
import json
import os
import random
import time

import numpy as np
import torch

from miniatlas.data5 import ClipPool
from miniatlas.flow5 import T_MIN, anchor_kw, sample_t
from miniatlas.model5 import Atlas5
from miniatlas.scene import compile_renderer
from miniatlas.vae5 import FluxVAE

GUIDE = 2.5


def student_grid(n=8, shift=3.0):
    """Noise levels of the consistency sampler: 1 = t_0 > ... > t_n = 0 (shifted to high noise)."""
    t = torch.linspace(1, 0, n + 1)
    return shift * t / (1 + (shift - 1) * t)


@torch.no_grad()
def student_rollout(student, batch, n_cond, exit_k, grid):
    """Generate views n_cond..V-1 of a batch (B = 1) autoregressively with the KV cache.
    Returns x_gen [1,V,...] (real conditioning views, then generated ones), the exit inputs
    z_exit [1,V,...] and their levels t_exit [1,V] (zeros for the conditioning views)."""
    x = batch["x"]
    V, dev = x.shape[1], x.device
    c2w, cam = batch["c2w"][0], batch["cam"]
    kv = []
    if "a_z" in batch and batch["a_mask"].any():
        m = batch["a_mask"][0]
        a_c2w = c2w[batch["a_view"][0][m]][None]
        kv.append(student.encode_anchors(batch["a_z"][:, m], batch["a_uv"][:, m], a_c2w, cam))
    cat = lambda: None if not kv else [tuple(torch.cat([b[l][j] for b in kv], 2) for j in (0, 1)) for l in range(len(kv[0]))]
    out, z_exit, t_exit = x.clone(), torch.zeros_like(x), torch.zeros(1, V, device=dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for v in range(V):
            if v >= n_cond:
                ctx = cat()
                z = torch.randn_like(x[0, v:v + 1])
                for i in range(exit_k):
                    t = grid[i].to(dev).expand(1)
                    xh = student.denoise(z, t, c2w[v:v + 1], cam, ctx).float()
                    if i == exit_k - 1:
                        z_exit[0, v], t_exit[0, v] = z[0], t
                    else:
                        tn = grid[i + 1].to(dev)
                        z = (1 - tn) * xh + tn * torch.randn_like(xh)
                out[0, v] = xh[0]
            kv.append(student.encode_view(out[0, v:v + 1], c2w[v:v + 1], cam, cat()))
    return out, z_exit, t_exit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="runs/v5/latest.pt")
    ap.add_argument("--out", default="runs/v5_distill")
    ap.add_argument("--steps", type=int, default=3000, help="critic updates (the student updates every 5th)")
    ap.add_argument("--lr_student", type=float, default=1e-5)
    ap.add_argument("--lr_critic", type=float, default=4e-5)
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
    teacher = Atlas5(**ck["config"]).to(dev).eval().requires_grad_(False)
    teacher.load_state_dict(ck["ema"])
    student, critic = copy.deepcopy(teacher).train().requires_grad_(True), copy.deepcopy(teacher).train().requires_grad_(True)
    opt_s = torch.optim.Adam(student.parameters(), lr=args.lr_student, betas=(0.0, 0.99))
    opt_c = torch.optim.Adam(critic.parameters(), lr=args.lr_critic, betas=(0.0, 0.99))
    grid = student_grid()
    print(f"distilling {args.init} (phase {ck.get('phase')}, step {ck['step']}) into an 8-step student", flush=True)
    step, t0, logs = 0, time.time(), {}
    last = os.path.join(args.out, "latest.pt")
    if os.path.exists(last):                                    # full resume
        st = torch.load(last, map_location=dev)
        student.load_state_dict(st["student"]); critic.load_state_dict(st["critic"])
        opt_s.load_state_dict(st["opt_s"]); opt_c.load_state_dict(st["opt_c"]); step = st["step"]
        print(f"resumed from step {step}", flush=True)
    elif os.path.exists(os.path.join(args.out, "ema.pt")):      # only the student was saved: critic restarts
        st = torch.load(os.path.join(args.out, "ema.pt"), map_location=dev)
        student.load_state_dict(st["ema"]); step = st["distilled"]["updates"]
        print(f"resumed student from step {step} (critic re-initialised from the teacher)", flush=True)
    while step < args.steps:
        n_gen = 8 if step < args.steps // 3 else (16 if step < 2 * args.steps // 3 else 24)   # growing rollouts
        n_cond = rng.randint(1, 3)
        batch = pool.batch(1, n_cond + n_gen, phase=2, p_cam_drop=0.0, max_anchor_views=1)
        exit_k = rng.randint(1, 8)
        x_gen, z_exit, t_exit = student_rollout(student.eval(), batch, n_cond, exit_k, grid)
        student.train()
        V = x_gen.shape[1]
        gen = torch.zeros(1, V, dtype=torch.bool, device=dev)
        gen[0, n_cond:] = True
        kw = anchor_kw(batch)
        no_cam = torch.zeros_like(batch["cam"])

        # critic: denoising loss on the student's generated views, given the generated history
        t = sample_t(1, V, x_gen.shape[-1] ** 2, 0.1, dev)
        tt = t[..., None, None, None]
        zc = (1 - tt) * x_gen + tt * torch.randn_like(x_gen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            xc = critic(zc, t, x_gen, batch["c2w"], batch["cam"], **kw).float()
        per = (x_gen - xc).pow(2).mean((2, 3, 4)) / t.clamp(min=T_MIN).pow(2)
        loss_c = per[gen].mean()
        opt_c.zero_grad(set_to_none=True)
        loss_c.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
        opt_c.step()
        logs.setdefault("critic", []).append(loss_c.item())

        if step % 5 == 0:                                       # student: replay + DMD
            t_in = torch.where(gen, t_exit, torch.zeros_like(t_exit))
            z_in = torch.where(gen[..., None, None, None], z_exit, x_gen)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                xs = student(z_in, t_in, x_gen, batch["c2w"], batch["cam"], **kw).float()
            tq = torch.rand(1, V, device=dev) * 0.96 + 0.02
            tqq = tq[..., None, None, None]
            zq = (1 - tqq) * xs.detach() + tqq * torch.randn_like(xs)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                xr_c = teacher(zq, tq, x_gen, batch["c2w"], batch["cam"], **kw).float()
                xr_u = teacher(zq, tq, x_gen, batch["c2w"], no_cam, **kw).float()
                x_real = xr_u + GUIDE * (xr_c - xr_u)
                x_fake = critic(zq, tq, x_gen, batch["c2w"], batch["cam"], **kw).float()
            norm = (xs.detach() - x_real).abs().mean((2, 3, 4), keepdim=True).clamp(min=1e-4)
            g = (x_fake - x_real) / norm
            target = (xs - g).detach()
            loss_s = 0.5 * (xs - target).pow(2).mean((2, 3, 4))[gen].mean()
            opt_s.zero_grad(set_to_none=True)
            loss_s.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt_s.step()
            logs.setdefault("dmd", []).append(loss_s.item())
            logs.setdefault("gap", []).append((x_gen[gen] - x_real[gen]).pow(2).mean().item())
        step += 1
        if step % 50 == 0:
            msg = " | ".join(f"{k} {np.mean(v):.4f}" for k, v in logs.items())
            print(f"step {step:6d} | {msg} | gen views {n_gen} | {50 / (time.time() - t0):.2f} it/s", flush=True)
            t0, logs = time.time(), {}
        if step % args.every == 0 or step == args.steps:
            torch.save(dict(ema=student.state_dict(), config=student.config, step=ck["step"], phase=ck.get("phase", 3),
                            arch="v5", V=32, vae="runs/flux2_vae", distilled=dict(steps=8, grid=grid.tolist(),
                                                                                    updates=step)),
                       os.path.join(args.out, "ema.pt"))
            torch.save(dict(student=student.state_dict(), critic=critic.state_dict(), opt_s=opt_s.state_dict(),
                            opt_c=opt_c.state_dict(), step=step), last + ".tmp")
            os.replace(last + ".tmp", last)
            with open(os.path.join(args.out, "metrics.jsonl"), "a") as f:
                f.write(json.dumps(dict(step=step)) + "\n")
            print(f"saved student at step {step}", flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
