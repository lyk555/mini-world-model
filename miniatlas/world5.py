"""v5 inference, following the Atlas report (Sec. 3.1, 4.2, A.4, A.5).

The world is a KV cache of blocks: the scale anchors, the input photos and every generated
view. A block is run through the network once, as a clean block attending to the blocks
it was given as context, and its keys/values (global layers only) are stored. A new view
attends to a chosen set of cached blocks; nothing already cached is recomputed.

- Units (A.4): the input view's depth sets the scene units exactly as in training (90th
  percentile disparity = 1). Atlas estimates that depth with MoGe-2; our renderer gives it.
- Scale anchors (A.4): 16 pixels of the input view, farthest-point sampled, with their depth.
- Camera guidance (A.3.4): every block is cached twice, with its cameras and with null
  cameras; x_hat = x_u + w (x_c - x_u), w = 2.5, 50 Euler steps.
- Rollouts (A.5): `hierarchical` generates keyframes spread evenly over the path first (in
  bit-reversal order, each attending to the inputs and the earlier keyframes), then every
  segment between two keyframes (each view attends to the inputs, all keyframes and the
  prior views of its segment); segments are independent and are generated in parallel.
  `window` is the sequential sliding window: the inputs plus the W most recent views, whose
  keys/values are recomputed whenever the window moves.
"""
import math

import os

import torch

from .camera import look_c2w  # noqa: F401  (re-exported for callers)
from .data5 import normalise, sample_anchors


def bit_reversal(n):
    """Order 0..n-1 coarse to fine (0, 4, 2, 6, 1, 5, 3, 7 for n = 8), for any n."""
    bits = max(1, math.ceil(math.log2(max(n, 2))))
    keys = sorted(range(1 << bits), key=lambda i: int(f"{i:0{bits}b}"[::-1], 2))
    return [i for i in keys if i < n]


def hierarchical_plan(n, every=8):
    """Keyframes spread evenly over a path of n views (bit-reversal order), then the segments
    between them. Returns (keys, segments): segments[j] lists the views of one segment in the
    order they are generated."""
    keys = sorted(set(round(i * (n - 1) / max(1, round((n - 1) / every))) for i in
                      range(round((n - 1) / every) + 1)))
    keys = [keys[i] for i in bit_reversal(len(keys))]
    ks = sorted(keys)
    segs = [list(range(a + 1, b)) for a, b in zip(ks[:-1], ks[1:]) if b > a + 1]
    return keys, segs


class AtlasWorld:
    def __init__(self, model, vae, cfg=2.5, steps=50, anchors=True, grid=None):
        """grid: noise levels of a distilled student's consistency sampler (no guidance then)."""
        self.m, self.vae, self.cfg, self.steps, self.use_anchors = model, vae, cfg, steps, anchors
        self.grid = None if grid is None else torch.tensor(grid)
        self.dev = next(model.parameters()).device
        self.scale, self.origin = None, None
        self.kv = {}            # block id -> (cond kv, uncond kv); kv = [(k, v)] per global layer
        self.c2w = {}           # block id -> camera in scene units
        self.lat = {}           # block id -> latent [128,g,g]
        self.inputs = []        # block ids of input photos (and "anchors" first if any)
        self.ctx_of = {}        # block id -> the block ids it attended to

    # ------------------------------------------------------------------ units
    def units(self, c2w):
        c = c2w.clone().float()
        c[..., :3, 3] = (c[..., :3, 3] - self.origin) * self.scale
        return c

    def _cat(self, ids, which):
        """Concatenate the cached kv of blocks `ids` for every global layer -> [(K, V)], or None."""
        if not ids:
            return None
        n = len(self.kv[ids[0]][which])
        return [tuple(torch.cat([self.kv[i][which][l][j] for i in ids], 2) for j in (0, 1)) for l in range(n)]

    def _batched_ctx(self, id_lists, which):
        """Contexts of equal length for a batch of views -> [(K, V)] with batch dim N."""
        ctxs = [self._cat(ids, which) for ids in id_lists]
        if ctxs[0] is None:
            return None
        return [tuple(torch.cat([c[l][j] for c in ctxs], 0) for j in (0, 1)) for l in range(len(ctxs[0]))]

    # ------------------------------------------------------------------ inputs
    @torch.no_grad()
    def observe(self, rgb, c2w, depth=None, bid=None):
        """Add an input photo: rgb [3,H,W] in [-1,1], c2w [4,4] in metres, depth [H,W] (metres).
        The first photo sets the units and, with its depth, provides the scale anchors."""
        if self.scale is None:
            assert depth is not None, "the first input needs a depth map to set the scene units"
            _, _, s = normalise(c2w[None], depth[None].float())
            self.scale, self.origin = s, c2w[:3, 3].float().clone()
            if self.use_anchors:
                uv, az = sample_anchors(depth.float() * s, n_max=16, keep_all=True)
                cu = self.units(c2w)[None, None].expand(1, len(az), 4, 4)
                cam1 = torch.ones(1, dtype=torch.bool, device=self.dev)
                kv_c = self.m.encode_anchors(az[None], uv[None], cu, cam1)
                kv_u = self.m.encode_anchors(az[None], uv[None], cu, ~cam1)
                self.kv["anchors"] = (kv_c, kv_u)
                self.inputs.append("anchors")
                self.anchor_uv, self.anchor_z = uv, az
        lat = self.vae.encode(rgb[None].float())[0]
        bid = bid if bid is not None else f"in{len([i for i in self.inputs if i != 'anchors'])}"
        self._commit(bid, lat, c2w, list(self.inputs))
        self.inputs.append(bid)
        return bid

    @torch.no_grad()
    def _commit(self, bid, lat, c2w, ctx_ids):
        cu = self.units(c2w)[None]
        cam1 = torch.ones(1, dtype=torch.bool, device=self.dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            kv_c = self.m.encode_view(lat[None], cu, cam1, self._cat(ctx_ids, 0))
            kv_u = self.m.encode_view(lat[None], cu, ~cam1, self._cat(ctx_ids, 1))
        self.kv[bid] = (kv_c, kv_u)
        self.c2w[bid], self.lat[bid], self.ctx_of[bid] = c2w, lat, list(ctx_ids)

    # ------------------------------------------------------------------ generation
    @torch.no_grad()
    def generate(self, items, seed=0):
        """items: list of (bid, c2w [4,4] metres, context block ids), all with contexts of equal
        length; they are denoised together. Each finished view is committed to the cache.
        Returns the latents [N,128,g,g]."""
        m, N = self.m, len(items)
        cu = torch.stack([self.units(c) for _, c, _ in items])
        ctx_c = self._batched_ctx([ids for _, _, ids in items], 0)
        ctx_u = self._batched_ctx([ids for _, _, ids in items], 1)
        cam = torch.ones(N, dtype=torch.bool, device=self.dev)
        g = torch.Generator(self.dev).manual_seed(seed)
        z = torch.randn(N, m.z_ch, m.g, m.g, device=self.dev, generator=g)
        ts = torch.linspace(1, 0, self.steps + 1, device=self.dev)
        if self.grid is not None:                         # distilled student: consistency sampler
            ts = self.grid.to(self.dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for i in range(len(ts) - 1):
                    xh = m.denoise(z, ts[i].expand(N), cu, cam, ctx_c).float()
                    z = xh if i == len(ts) - 2 else (1 - ts[i + 1]) * xh + ts[i + 1] * torch.randn(
                        xh.shape, device=self.dev, generator=g)
            for (bid, c2w, ids), lat in zip(items, z):
                self._commit(bid, lat, c2w, ids)
            return z
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(self.steps):
                t = ts[i].expand(N)
                xc = m.denoise(z, t, cu, cam, ctx_c)
                if self.cfg != 1.0:
                    xu = m.denoise(z, t, cu, ~cam, ctx_u)
                    xc = xu + self.cfg * (xc - xu)
                z = z + (ts[i + 1] - ts[i]) * (z - xc) / ts[i]
        for (bid, c2w, ids), lat in zip(items, z):
            self._commit(bid, lat, c2w, ids)
        return z

    @torch.no_grad()
    def decode(self, bids):
        return self.vae.decode(torch.stack([self.lat[b] for b in bids]))

    # ------------------------------------------------------------------ rollouts
    def rollout(self, cams, mode="hierarchical", every=8, W=24, seed=0, on_view=None):
        """Generate views at cameras cams (list of [4,4], metres). Returns the generation order.
        on_view(index, seconds) is called after each committed view (for logging)."""
        import time
        n, order = len(cams), []
        base = list(self.inputs)

        par = int(os.environ.get("MWM_PAR", "4"))      # segments denoised together (8 GB: batched contexts)

        def run(group, ctx_fn):
            torch.cuda.synchronize()
            t0 = time.time()
            for c in range(0, len(group), par):
                sub = group[c:c + par]
                self.generate([(f"v{i}", cams[i], ctx_fn(i)) for i in sub], seed=seed * 100003 + sub[0])
            torch.cuda.synchronize()
            dt = (time.time() - t0) / len(group)
            for i in group:
                order.append(i)
                if on_view:
                    on_view(i, dt)

        if mode == "hierarchical":
            keys, segs = hierarchical_plan(n, every)
            done = []
            for k in keys:
                run([k], lambda i, d=list(done): base + [f"v{j}" for j in d])
                done.append(k)
            keyids = [f"v{k}" for k in keys]
            longest = max((len(s) for s in segs), default=0)
            for step in range(longest):                    # step-th view of every segment, in parallel
                group = [s[step] for s in segs if step < len(s)]
                seg_of = {s[step]: s for s in segs if step < len(s)}
                run(group, lambda i: base + keyids + [f"v{j}" for j in seg_of[i][:seg_of[i].index(i)]])
        elif mode == "window":
            for i in range(n):
                win = [f"v{j}" for j in order[-W:]]
                if order and len(order) > W:              # the window moved: recompute its keys/values
                    for j, b in enumerate(win):
                        self._commit(b, self.lat[b], self.c2w[b], base + win[:j])
                run([i], lambda i: base + win)
        else:
            raise ValueError(mode)
        return order


class KVWorld:
    """One view at a time, for explore.py / make_demo.py. Context of a new view: the input photos
    (and anchors) plus the earlier views that best cover it (SpatialMemory.retrieve), up to the
    trained sequence length, all read from the KV cache. Views are returned in image space,
    x [4,H,W] = RGB + encoded depth in [-1,1]; depth comes from the Atlas-3D head when the
    checkpoint has one (runs/v5_3d), otherwise a flat 2 m placeholder (the map is then meaningless)."""

    def __init__(self, model):
        from .world import SpatialMemory
        grid = (model.distilled or {}).get("grid")
        self.w = AtlasWorld(model, model.vae, cfg=1.0 if grid else 2.5, steps=50, grid=grid)
        self.m, self.mem, self.bids, self.n = model, SpatialMemory(model.image_res), [], 0

    def _depth(self, bid, rgb):
        """Metric depth [H,W] of block bid (rgb [3,H,W] in [-1,1]), seen together with the first input."""
        import torch.nn.functional as F
        H = rgb.shape[-1]
        if self.m.head3d is None:
            return torch.full((H, H), 2.0, device=rgb.device)
        from .atlas3d import DEPTH_RES, estimate_depth
        ids = [b for b in self.w.inputs if b != "anchors"][:1]
        ids = ids + [bid] if bid not in ids else ids
        lat = torch.stack([self.w.lat[b] for b in ids])
        c2w = torch.stack([self.w.units(self.w.c2w[b]) for b in ids])
        imgs = torch.stack([self._rgb[b] for b in ids])
        lz, _, _ = estimate_depth(self.m, self.m.head3d, lat, c2w, F.interpolate(imgs, size=DEPTH_RES, mode="area"))
        z = torch.exp(lz[-1]) / self.w.scale
        return F.interpolate(z[None, None], size=H, mode="bilinear", align_corners=False)[0, 0]

    @torch.no_grad()
    def observe(self, x, c2w):
        """An input photo x [4,H,W] (RGB + encoded depth, as from data.encode_views), c2w [4,4] metres."""
        from .camera import dec_depth
        if not hasattr(self, "_rgb"):
            self._rgb = {}
        bid = self.w.observe(x[:3], c2w, depth=dec_depth(x[3]))
        self._rgb[bid] = x[:3].float()
        self.mem.add(x, c2w, None, real=True)
        self.bids.append(bid)

    @torch.no_grad()
    def generate(self, c2w, steps=None, cfg=None):
        """The view at c2w [4,4] (metres) -> (x [4,H,W], indices into self.mem of its context views).
        steps / cfg are ignored: v5 uses its own sampler (50 steps with camera CFG 2.5, or the
        distilled student's 8 steps)."""
        from .camera import enc_depth
        if not hasattr(self, "_rgb"):
            self._rgb = {}
        if self.w.scale is None:                          # imagine mode: no photo yet, units from a 2 m room
            self.w.scale, self.w.origin = 0.5, c2w[:3, 3].float().clone()
        fixed = [b for b in self.w.inputs]
        room = max(0, self.m.max_views - 1 - len([b for b in fixed if b != "anchors"]))
        picks = [i for i in self.mem.retrieve(c2w, len(self.mem)) if not self.mem.real[i]][:room]
        ctx = fixed + [self.bids[i] for i in picks]
        bid = f"g{self.n}"
        self.n += 1
        self.w.generate([(bid, c2w, ctx)], seed=self.n)
        rgb = self.w.decode([bid])[0].float().clamp(-1, 1)
        self._rgb[bid] = rgb
        x = torch.cat([rgb, enc_depth(self._depth(bid, rgb))[None]], 0)
        self.mem.add(x, c2w, None)
        self.bids.append(bid)
        idx = [i for i, b in enumerate(self.bids) if b in ctx]
        return x, idx
