"""v5 training data, following the Atlas report (Sec. 3.4, A.4, B.1-B.3) on our synthetic rooms.

The rooms and the renderer are the project's own dataset. Everything built on top of them
follows Atlas:

- Clips. Atlas samples views from posed videos. Each room gets a handheld-video-like camera
  path (`sample_clips`): walking with turns away from walls, stopping to look around.
- Covisibility (B.3). C_ij = the fraction of frame i's pixels that frame j sees (depth test),
  symmetrised with max. Frames i, j are linked when 0 < C_ij <= 1/2.
- Lanes (B.3, Fig. B3). A view-generation sequence is a simple path in that graph, found by
  randomised depth-first search, arranged in one of five orders (time, shuffled,
  interpolation, keyframes+fill, keyframes+fill in time order). Dense lanes take 2-8
  keyframes by farthest-point sampling and fill with a window of regularly spaced frames.
- Normalisation (A.4). Each sequence is recentred and scaled so that its 90th-percentile
  disparity is 1; from phase 2 on the scene is rescaled by lambda, log2 lambda ~ U(-3, 3).
- Scale anchors (A.4). Up to 16 pixels per view, chosen by farthest-point sampling in image
  space, keeping a random prefix of 1-16; each carries its z-depth in scene units.
  Our renderer gives exact depth, so the uncertainty filter of the report is not needed.
- Dropout (Tab. B1). Cameras are dropped for a whole sample with p = .1 (camera guidance);
  anchors with p = .3.
- Static scenes: every timestamp is zero (Sec. 3.4).
"""
import math
import random

import numpy as np
import torch

from .camera import cam_dirs, look_c2w
from .scene import render, sample_positions, valid_positions

CLIP_N = 96            # frames per clip
COVIS_RES = 32         # resolution at which covisibility is measured
ORDERS = ("time", "shuffle", "interp", "keyfill", "keyfill_time")


# ----------------------------------------------------------------------------- clips
@torch.no_grad()
def sample_clips(scn, N=CLIP_N):
    """A camera path through each room, like a handheld video: walk (turning away from walls),
    turn on the spot, look up and down a little. Returns c2w [B,N,4,4]."""
    B, dev = scn.B, scn.room.device
    r = lambda *s: torch.rand(*s, device=dev)
    pos = sample_positions(scn, 1)[:, 0]
    pos[:, 1] = 1.1 + 0.6 * r(B)
    yaw = (r(B) * 2 - 1) * math.pi
    pitch = 0.15 * torch.randn(B, device=dev)
    mode = (r(B) * 3).long()                     # 0 walk, 1 turn left, 2 turn right
    speed = 0.1 + 0.2 * r(B)
    turn = math.radians(6) + math.radians(14) * r(B)
    out = []
    for _ in range(N):
        out.append(look_c2w(pos, yaw, pitch))
        switch = r(B) < 0.12
        mode = torch.where(switch, (r(B) * 3).long(), mode)
        speed = torch.where(switch, 0.1 + 0.2 * r(B), speed)
        turn = torch.where(switch, math.radians(6) + math.radians(14) * r(B), turn)
        walk = mode == 0
        yaw = yaw + torch.where(walk, 0.05 * torch.randn(B, device=dev),
                                torch.where(mode == 1, turn, -turn))
        step = torch.where(walk, speed, 0.03 * r(B))
        new = pos.clone()
        moved = torch.zeros(B, dtype=torch.bool, device=dev)
        for _try in range(10):                   # turn away from walls and objects
            q = pos + step[:, None] * torch.stack([torch.sin(yaw), 0.02 * torch.randn(B, device=dev),
                                                   torch.cos(yaw)], -1)
            ok = valid_positions(scn, q[:, None], margin=0.4)[:, 0] & ~moved
            new = torch.where(ok[:, None], q, new)
            moved |= ok
            yaw = torch.where(moved, yaw, yaw + math.radians(35))
        pos = new
        pitch = (pitch + 0.04 * torch.randn(B, device=dev)).clamp(-0.45, 0.45)
    return torch.stack(out, 1)


@torch.no_grad()
def covisibility(c2w, z, tol=0.05):
    """c2w [B,N,4,4], z-depth [B,N,h,w] -> C [B,N,N]: fraction of frame i's pixels visible in j."""
    B, N, h, w = z.shape
    d = cam_dirs(h, w, z.device)                                       # [h,w,3], z = 1
    pc = (d[None, None] * z[..., None]).reshape(B, N, -1, 3)           # camera-space points
    pw = torch.einsum("bnpj,bnij->bnpi", pc, c2w[..., :3, :3]) + c2w[:, :, None, :3, 3]
    f = d[0, 1, 0] - d[0, 0, 0]                                        # 1 / focal in pixels
    C = torch.zeros(B, N, N, device=z.device)
    for j in range(N):
        R, t = c2w[:, j, :3, :3], c2w[:, j, :3, 3]
        q = torch.einsum("bnpi,bij->bnpj", pw - t[:, None, None], R)   # into camera j
        zz = q[..., 2]
        u = q[..., 0] / zz.clamp(min=1e-4) / f + w / 2
        v = q[..., 1] / zz.clamp(min=1e-4) / f + h / 2
        inside = (zz > 1e-3) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        ui, vi = u.long().clamp(0, w - 1), v.long().clamp(0, h - 1)
        zj = torch.gather(z[:, j].reshape(B, 1, -1).expand(B, N, -1), 2, vi * w + ui)
        vis = inside & ((zz - zj).abs() < tol * zj)
        C[:, :, j] = vis.float().mean(-1)
    return C


# ----------------------------------------------------------------------------- view selection
def _dfs_path(adj, V, rng, tries=8):
    """A simple path of V frames in the graph adj [N,N] (bool), by randomised depth-first search."""
    N = adj.shape[0]
    best = []
    for _ in range(tries):
        path, seen = [rng.randrange(N)], set()
        seen.add(path[0])
        stack = [[j for j in np.flatnonzero(adj[path[0]]) if j not in seen]]
        rng.shuffle(stack[0])
        steps = 0
        while path and len(path) < V and steps < 4000:
            steps += 1
            if stack[-1]:
                j = stack[-1].pop()
                if j in seen:
                    continue
                path.append(j)
                seen.add(j)
                nxt = [k for k in np.flatnonzero(adj[j]) if k not in seen]
                rng.shuffle(nxt)
                stack.append(nxt)
            else:                                   # dead end: backtrack
                stack.pop()
                seen.discard(path.pop())
        if len(path) > len(best):
            best = list(path)
        if len(best) == V:
            break
    return best


def _fps(C, k, rng, pool=None):
    """Farthest-point (least covisible) sampling of k frames: argmin_j max_{i in K} C_ij."""
    pool = list(range(C.shape[0])) if pool is None else list(pool)
    K = [rng.choice(pool)]
    while len(K) < k:
        rest = [j for j in pool if j not in K]
        if not rest:
            break
        K.append(min(rest, key=lambda j: (C[K, j].max(), rng.random())))
    return K


def _greedy_fill(C, chosen, fill):
    """Append the fill frames greedily by overlap with what is already in the sequence."""
    chosen, fill = list(chosen), list(fill)
    while fill:
        j = max(fill, key=lambda j: C[chosen, j].max() if chosen else 0)
        chosen.append(j)
        fill.remove(j)
    return chosen


def select_views(C, V, rng, p_dense=0.4):
    """Frame indices of one training sequence, in generation order, and the lane it came from."""
    N = C.shape[0]
    if rng.random() < p_dense:                      # dense lane: keyframes, then a window of frames
        k = rng.randint(2, min(8, V - 1))
        keys = _fps(C, k, rng)
        stride = rng.choice((1, 1, 2, 3))
        n = V - k
        start = rng.randrange(max(1, N - n * stride))
        window = [f for f in range(start, N, stride) if f not in keys][:n]
        extra = [f for f in rng.sample(range(N), N) if f not in keys and f not in window]
        return keys + window + extra[:V - k - len(window)], "dense"
    adj = (C > 0) & (C <= 0.5)
    np.fill_diagonal(adj, False)
    order = rng.choice(ORDERS)
    if order.startswith("keyfill"):
        k = rng.randint(2, min(8, V - 1))
        keys = _fps(C, k, rng)
        sub = adj.copy()
        sub[keys] = False
        sub[:, keys] = False
        fill = [f for f in _dfs_path(sub, V - k, rng) if f not in keys]
        fill += [f for f in rng.sample(range(N), N) if f not in keys and f not in fill][:V - k - len(fill)]
        if order == "keyfill_time":
            return sorted(keys) + sorted(fill), order
        return _greedy_fill(C, keys, fill), order
    path = _dfs_path(adj, V, rng)
    path += [f for f in rng.sample(range(N), N) if f not in path][:V - len(path)]
    if order == "time":
        return sorted(path), order
    if order == "shuffle":
        return rng.sample(path, V), order
    k = rng.randint(2, min(8, V - 1))              # interpolation: random views, then fill by overlap
    first = rng.sample(path, k)
    return _greedy_fill(C, first, [f for f in path if f not in first]), order


# ----------------------------------------------------------------------------- normalisation, anchors
def normalise(c2w, z, lam=None):
    """Recentre the cameras and scale so the 90th-percentile disparity of z is 1, then by lam.
    c2w [V,4,4], z [V,H,W] (one sequence). Returns c2w, z, scale (new units per metre)."""
    disp = 1.0 / z.clamp(min=1e-3)
    k = torch.quantile(disp.flatten()[::7].float(), 0.9).item()
    s = k * (1.0 if lam is None else lam)
    c2w = c2w.clone()
    c2w[:, :3, 3] = (c2w[:, :3, 3] - c2w[:, :3, 3].mean(0)) * s
    return c2w, z * s, s


def sample_anchors(z, n_max=16, rng=None, pool=2048, keep_all=False):
    """Farthest-point sampling in image space on one depth map z [H,W]; keep a random prefix of
    1..n_max. Returns pixel coordinates uv [n,2] (x, y; continuous, pixel centres) and depths [n]."""
    rng = rng or random
    H, W = z.shape
    valid = torch.nonzero(z > 1e-3)
    if len(valid) == 0:
        return torch.zeros(0, 2, device=z.device), torch.zeros(0, device=z.device)
    cand = valid[torch.randperm(len(valid), device=z.device)[:pool]].float()       # (y, x)
    chosen = [rng.randrange(len(cand))]
    dist = (cand - cand[chosen[0]]).pow(2).sum(-1)
    for _ in range(n_max - 1):
        j = int(dist.argmax())
        chosen.append(j)
        dist = torch.minimum(dist, (cand - cand[j]).pow(2).sum(-1))
    chosen = chosen if keep_all else chosen[:rng.randint(1, n_max)]
    yx = cand[chosen].long()
    uv = torch.stack([yx[:, 1], yx[:, 0]], -1).float() + 0.5
    return uv, z[yx[:, 0], yx[:, 1]]


# ----------------------------------------------------------------------------- batches
@torch.no_grad()
def make_batch(scn, V, res, vae, phase=1, rng=None, p_cam_drop=0.1, p_anchor_drop=0.3,
               max_anchor_views=1, a_max=None, p_dense=0.4, clips=None):
    """One training batch: B sequences (one per room) of V views at res x res.

    Returns dict:
      x       [B,V,128,res/16,res/16]  clean latents in generation order
      c2w     [B,V,4,4]   normalised cameras (scene units)
      cam     [B]         False = cameras dropped for this sample (null camera)
      a_uv    [B,A,2]     anchor pixel (x, y) in its view, a_z [B,A] depth, a_view [B,A] view index,
      a_mask  [B,A]       which anchor slots are real (A = 16 * max_anchor_views)
      rgb     [B,V,3,res,res] in [-1,1], depth [B,V,res,res] (scene units)   (previews / Atlas-3D)
      lane    list of lane names
    """
    rng = rng or random
    B, dev = scn.B, scn.room.device
    clips = sample_clips(scn) if clips is None else clips
    _, zc = render(scn, clips, COVIS_RES, COVIS_RES, ss=1)
    C = covisibility(clips, zc)
    C = torch.maximum(C, C.transpose(1, 2)).cpu().numpy()
    idx, lanes = [], []
    for b in range(B):
        if V == 1:
            sel, lane = [rng.randrange(clips.shape[1])], "single"
        else:
            sel, lane = select_views(C[b], V, rng, p_dense)
        idx.append(sel)
        lanes.append(lane)
    idx = torch.tensor(idx, device=dev)
    c2w = torch.gather(clips, 1, idx[..., None, None].expand(B, V, 4, 4))
    rgb, z = render(scn, c2w, res, res)
    rgb = rgb * 2 - 1
    x = vae.encode(rgb.flatten(0, 1)).unflatten(0, (B, V))

    A = 16 * max_anchor_views if a_max is None else a_max
    a_uv = torch.zeros(B, A, 2, device=dev)
    a_z = torch.ones(B, A, device=dev)
    a_view = torch.zeros(B, A, dtype=torch.long, device=dev)
    a_mask = torch.zeros(B, A, dtype=torch.bool, device=dev)
    c2w_n, z_n = torch.empty_like(c2w), torch.empty_like(z)
    for b in range(B):
        lam = 2.0 ** rng.uniform(-3, 3) if phase >= 2 else None
        c2w_n[b], z_n[b], _ = normalise(c2w[b], z[b], lam)
        if phase >= 2 and rng.random() >= p_anchor_drop:
            views = rng.sample(range(V), rng.randint(1, min(max_anchor_views, V)))
            n = 0
            for v in views:
                uv, az = sample_anchors(z_n[b, v], rng=rng)
                k = len(az)
                a_uv[b, n:n + k], a_z[b, n:n + k], a_view[b, n:n + k] = uv, az, v
                a_mask[b, n:n + k] = True
                n += k
    cam = torch.tensor([rng.random() >= p_cam_drop for _ in range(B)], device=dev)
    return dict(x=x, c2w=c2w_n, cam=cam, a_uv=a_uv, a_z=a_z, a_view=a_view, a_mask=a_mask,
                rgb=rgb, depth=z_n, lane=lanes)


# ----------------------------------------------------------------------------- clip pool
class ClipPool:
    """Rendered and VAE-encoded clips, reused for several training sequences each.

    Encoding a 256 x 256 view with the FLUX.2 VAE costs about as much as training on it, so
    each clip is rendered and encoded once (all CLIP_N frames) and then serves `uses`
    sequences before it is replaced by a new room. Keeps on the GPU per clip: latents
    [N,128,16,16] (bf16), depth [N,128,128] (fp16, metres), cameras, covisibility (CPU).
    """

    def __init__(self, vae, size=32, uses=24, res=256, device="cuda", rng=None, new_per_fill=4):
        from .scene import sample_scenes
        self._sample_scenes = sample_scenes
        self.vae, self.size, self.uses, self.res, self.dev = vae, size, uses, res, device
        self.rng = rng or random.Random()
        self.new_per_fill = new_per_fill
        self.clips = []
        while len(self.clips) < size:
            self._add(min(new_per_fill, size - len(self.clips)))

    @torch.no_grad()
    def _add(self, k):
        scn = self._sample_scenes(k, self.dev)
        c2w = sample_clips(scn)
        _, zc = render(scn, c2w, COVIS_RES, COVIS_RES, ss=1)
        C = covisibility(c2w, zc)
        C = torch.maximum(C, C.transpose(1, 2)).cpu().numpy()
        N = c2w.shape[1]
        for b in range(k):
            lat, dep = [], []
            for i in range(0, N, 16):
                rgb, z = render(scn[b:b + 1], c2w[b:b + 1, i:i + 16], self.res, self.res)
                lat.append(self.vae.encode(rgb[0] * 2 - 1).to(torch.bfloat16))
                dep.append(torch.nn.functional.avg_pool2d(z[0][:, None], self.res // 128)[:, 0].half())
            self.clips.append(dict(scene=scn[b:b + 1], c2w=c2w[b], lat=torch.cat(lat), depth=torch.cat(dep),
                                   C=C[b], left=self.uses))

    def take(self, B):
        """B clips (distinct when possible); retire the ones that are used up."""
        idx = self.rng.sample(range(len(self.clips)), min(B, len(self.clips)))
        idx += [self.rng.randrange(len(self.clips)) for _ in range(B - len(idx))]
        out = [self.clips[i] for i in idx]
        for c in out:
            c["left"] -= 1
        dead = [i for i, c in enumerate(self.clips) if c["left"] <= 0]
        for i in sorted(dead, reverse=True):
            self.clips.pop(i)
        while len(self.clips) < self.size:
            self._add(min(self.new_per_fill, self.size - len(self.clips)))
        return out

    def batch(self, B, V, phase=1, p_cam_drop=0.1, p_anchor_drop=0.3, max_anchor_views=1, p_dense=0.4):
        """Same output as make_batch (without rgb): x, c2w, cam, a_*, depth (128 x 128), lane."""
        rng, dev = self.rng, self.dev
        if V == 1:                     # single views: a few clips serve the whole batch
            few = self.take(min(B, 4))
            clips = [rng.choice(few) for _ in range(B)]
        else:
            clips = self.take(B)
        xs, cs, ds, lanes, src = [], [], [], [], []
        A = 16 * max_anchor_views if phase >= 2 else 0
        a_uv = torch.zeros(B, A, 2, device=dev)
        a_z = torch.ones(B, A, device=dev)
        a_view = torch.zeros(B, A, dtype=torch.long, device=dev)
        a_mask = torch.zeros(B, A, dtype=torch.bool, device=dev)
        up = self.res / clips[0]["depth"].shape[-1]
        for b, c in enumerate(clips):
            if V == 1:
                sel, lane = [rng.randrange(len(c["c2w"]))], "single"
            else:
                sel, lane = select_views(c["C"], V, rng, p_dense)
            sel = torch.tensor([int(s) for s in sel], device=dev)
            lam = 2.0 ** rng.uniform(-3, 3) if phase >= 2 else None
            c2w, z, sc = normalise(c["c2w"][sel], c["depth"][sel].float(), lam)
            src.append(dict(clip=c, sel=sel, scale=sc, center=c["c2w"][sel][:, :3, 3].mean(0)))
            xs.append(c["lat"][sel].float())
            cs.append(c2w)
            ds.append(z)
            lanes.append(lane)
            if A and rng.random() >= p_anchor_drop:
                n = 0
                for v in rng.sample(range(V), rng.randint(1, min(max_anchor_views, V))):
                    uv, az = sample_anchors(z[v], rng=rng)
                    k = len(az)
                    a_uv[b, n:n + k], a_z[b, n:n + k], a_view[b, n:n + k] = uv * up, az, v
                    a_mask[b, n:n + k] = True
                    n += k
        cam = torch.tensor([rng.random() >= p_cam_drop for _ in range(B)], device=dev)
        out = dict(x=torch.stack(xs), c2w=torch.stack(cs), cam=cam, depth=torch.stack(ds), lane=lanes, src=src)
        if A:
            out.update(a_uv=a_uv, a_z=a_z, a_view=a_view, a_mask=a_mask)
        return out
