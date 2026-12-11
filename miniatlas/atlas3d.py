"""Atlas-3D: post-training v5 to predict depth maps and Gaussian splats (report Sec. 3.3, G.1).

Depth maps are a new block type. A depth map is log-depth in pixel space (no VAE), split into
patches so that it has as many tokens as the image latent of its view (16 x 16), and its
tokens carry the camera and positions of that view. A depth sequence holds all posed images
first, as clean inputs, then the depth maps, one block each:

    images  I_1 .. I_V        clean (t = 0), block-causal among themselves
    depth   D_1 .. D_{V-1}    clean copies (teacher forcing), attend to all images and D_<=i
    depth   N_1 .. N_V        to be estimated: pure noise (t = 1); attend to all images, D_<i, self

A light dense head regresses log-depth and a confidence from the N_i tokens in one step.
A Gaussian branch predicts per-pixel Gaussians on top of the unprojected depth: a colour
residual, opacity, a scale relative to the pixel footprint, a rotation and a bounded offset
along the ray; a small convolutional branch (5 layers, <= 64 channels) refines them from the
image, the Gaussians, the depth, its gradients and the confidence.

Losses: confidence-weighted L1 in log-depth plus a gradient-matching term (G1); rendering
L1 + SSIM at held-out and input views, a scale-range and a volume regulariser (G3). LPIPS is
left out (it needs extra pretrained weights). The backbone is trained on, the heads from
scratch; view-synthesis batches are mixed in to keep the backbone's view synthesis.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .camera import cam_dirs, focal
from .model5 import Atlas5, create_block_mask
from .splat import render as splat_render

DEPTH_RES = 128           # depth maps / Gaussians at 128 x 128: 8 x 8 pixel patches per token
G_CH = 11                 # colour residual 3, opacity 1, log-scale 3, rotation 4
OFF_MAX = 1.5             # offset along the ray, in pixel footprints


def patchify(x, p):
    """[N,C,H,W] -> [N,(H/p)(W/p),C*p*p]"""
    N, C, H, W = x.shape
    return x.view(N, C, H // p, p, W // p, p).permute(0, 2, 4, 1, 3, 5).reshape(N, (H // p) * (W // p), C * p * p)


def unpatchify(x, p, C, H, W):
    N = x.shape[0]
    return x.view(N, H // p, W // p, C, p, p).permute(0, 3, 1, 4, 2, 5).reshape(N, C, H, W)


class Head3D(nn.Module):
    def __init__(self, dim=512, g=16, res=DEPTH_RES):
        super().__init__()
        self.g, self.res, self.p = g, res, res // g
        pp = self.p * self.p
        self.depth_in = nn.Linear(pp, dim, bias=False)
        self.depth_out = nn.Linear(dim, 2 * pp)                     # log-depth, confidence logit
        self.gauss_out = nn.Linear(dim, (G_CH + 1) * pp)            # + offset along the ray
        nn.init.zeros_(self.gauss_out.weight)
        nn.init.zeros_(self.gauss_out.bias)
        ch = [3 + G_CH + 1 + 1 + 2 + 1, 64, 64, 64, 32]
        layers = []
        for a, b in zip(ch[:-1], ch[1:]):
            layers += [nn.Conv2d(a, b, 3, padding=1), nn.SiLU()]
        layers.append(nn.Conv2d(ch[-1], G_CH, 3, padding=1))
        self.refine = nn.Sequential(*layers)
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def heads(self, h, rgb):
        """h [N,P,D] features of the depth tokens, rgb [N,3,res,res] in [-1,1] ->
        log-depth [N,res,res], confidence logit [N,res,res], Gaussian params [N,G_CH+1,res,res]."""
        N, r, p = h.shape[0], self.res, self.p
        d = unpatchify(self.depth_out(h.float()), p, 2, r, r)
        logz, conf = d[:, 0], d[:, 1]
        hg = 0.1 * h.float() + 0.9 * h.float().detach()          # Gaussian loss reaches the backbone x 0.1
        gp = unpatchify(self.gauss_out(hg), p, G_CH + 1, r, r)
        gx = F.pad(logz[:, None], (0, 1, 0, 0), mode="replicate").diff(dim=-1)
        gy = F.pad(logz[:, None], (0, 0, 0, 1), mode="replicate").diff(dim=-2)
        res_in = torch.cat([rgb, gp[:, :G_CH], gp[:, G_CH:], logz[:, None], gx, gy, conf[:, None]], 1)
        gp = torch.cat([gp[:, :G_CH] + self.refine(res_in.detach()), gp[:, G_CH:]], 1)
        return logz, conf, gp


def load_head(ck, device):
    head = Head3D(**ck.get("head3d_config", {})).to(device).eval()
    head.load_state_dict(ck["head3d"])
    return head


# ----------------------------------------------------------------------------- sequences
def depth_masks(V, P, B, dev):
    """Global / local masks for [images 1..V, clean depth 1..V-1, noisy depth 1..V]."""
    kind = torch.cat([torch.zeros(V * P), torch.ones((V - 1) * P), torch.full((V * P,), 2.0)]).to(dev).long()
    idx = torch.cat([torch.arange(V).repeat_interleave(P), torch.arange(V - 1).repeat_interleave(P),
                     torch.arange(V).repeat_interleave(P)]).to(dev)
    L = kind.shape[0]

    def glob(b, h, q, k):
        kq, kk, iq, ik = kind[q], kind[k], idx[q], idx[k]
        img = (kq == 0) & (kk == 0) & (ik <= iq)
        dep = (kq > 0) & (kk == 0)
        cln = (kq == 1) & (kk == 1) & (ik <= iq)
        noi = (kq == 2) & (((kk == 1) & (ik < iq)) | ((kk == 2) & (ik == iq)))
        return img | dep | cln | noi

    def loc(b, h, q, k):
        return (kind[q] == kind[k]) & (idx[q] == idx[k])

    if create_block_mask is not None and torch.device(dev).type == "cuda":
        return (create_block_mask(glob, 1, None, L, L, device=dev, _compile=True),
                create_block_mask(loc, 1, None, L, L, device=dev, _compile=True))
    q, k = torch.arange(L, device=dev)[:, None], torch.arange(L, device=dev)[None]
    return glob(0, 0, q, k), loc(0, 0, q, k)


def depth_forward(model: Atlas5, head: Head3D, x, c2w, logz, rgb, noise=None):
    """Teacher-forced depth estimation for B sequences of V posed images.
    x [B,V,128,16,16] image latents, c2w [B,V,4,4], logz [B,V,res,res] (log-depth of the clean
    depth copies: ground truth, or predictions for scheduled sampling), rgb [B,V,3,res,res].
    Returns predicted log-depth, confidence logit [B,V,res,res], Gaussian params [B,V,G,res,res]."""
    B, V = x.shape[:2]
    g, D, dev = model.g, model.dim, x.device
    P = g * g
    tok = lambda a: a.flatten(3).transpose(2, 3)
    hi = model.embed(tok(x)).reshape(B, V * P, D)
    hd = head.depth_in(patchify(logz[:, :V - 1].flatten(0, 1)[:, None], head.p).to(hi.dtype)).reshape(B, (V - 1) * P, D)
    noise = torch.randn(B * V, 1, head.res, head.res, device=dev) if noise is None else noise
    hn = head.depth_in(patchify(noise, head.p).to(hi.dtype)).reshape(B, V * P, D)
    m0 = model.modulation(torch.zeros(1, device=dev))
    m1 = model.modulation(torch.ones(1, device=dev))
    n0, n1 = (2 * V - 1) * P, V * P
    mod = [torch.cat([a[:, None].expand(B, n0, D), b[:, None].expand(B, n1, D)], 1) for a, b in zip(m0, m1)]
    cam = torch.ones(B * V, dtype=torch.bool, device=dev)
    rot, rmap = model.view_attrs(c2w.reshape(B * V, 4, 4), cam)
    per = lambda a: a.reshape(B, V * P, *a.shape[2:])
    rep = lambda a: torch.cat([per(a), per(a)[:, :(V - 1) * P], per(a)], 1)
    rot = [rep(r) for r in rot]
    rice = [rep(m) for m in rmap]
    gm, lm = depth_masks(V, P, B, dev)
    h = model.stack(torch.cat([hi, hd, hn], 1), mod, rot, rice, gm, lm)
    out = h[:, -V * P:].reshape(B * V, P, D)
    lz, conf, gp = head.heads(out, rgb.flatten(0, 1))
    r = head.res
    return lz.view(B, V, r, r), conf.view(B, V, r, r), gp.view(B, V, -1, r, r)


# ----------------------------------------------------------------------------- losses
def depth_loss(pred, conf_logit, gt_logz, alpha=0.2):
    """Confidence-weighted L1 in log-depth plus gradient matching (VGGT-style, report Eq. G1)."""
    e = pred - gt_logz
    c = 1 + torch.exp(conf_logit.clamp(max=10))
    gx = e[..., :, 1:] - e[..., :, :-1]
    gy = e[..., 1:, :] - e[..., :-1, :]
    grad = F.pad(gx.abs(), (0, 1)) + F.pad(gy.abs(), (0, 0, 0, 1))
    return (c * (e.abs() + grad)).mean() - alpha * torch.log(c).mean()


def gaussians(gp, logz, rgb, c2w):
    """Per-pixel Gaussians of one view. gp [G+1,r,r], logz [r,r] (scene units), rgb [3,r,r] in
    [-1,1], c2w [4,4] -> means, quats, scales, opacity, colours (flattened), and the raw log-scale
    multipliers for the regulariser."""
    r = logz.shape[-1]
    z = torch.exp(logz)
    fp = z / focal(r)                                             # pixel footprint
    dirs = cam_dirs(r, r, logz.device)                           # z = 1
    off = OFF_MAX * torch.tanh(gp[G_CH]) * fp
    pc = dirs * (z + off)[..., None]
    means = pc.reshape(-1, 3) @ c2w[:3, :3].T + c2w[:3, 3]
    col = ((rgb + 1) / 2 + gp[0:3]).clamp(0, 1).permute(1, 2, 0).reshape(-1, 3)
    opacity = torch.sigmoid(gp[3] + 2.0).reshape(-1)
    logs = gp[4:7]
    scales = (fp[None] * torch.exp(logs)).permute(1, 2, 0).reshape(-1, 3)
    quats = gp[7:11].permute(1, 2, 0).reshape(-1, 4) + torch.tensor([1.0, 0, 0, 0], device=gp.device)
    # rotate the Gaussian frame into the world (camera axes)
    return means, quats, scales, opacity, col, logs


def ssim(a, b):
    """Mean SSIM of images [3,H,W] in [0,1] (11 x 11 Gaussian window)."""
    w = torch.exp(-(torch.arange(11, device=a.device) - 5.0) ** 2 / (2 * 1.5 ** 2))
    w = (w[:, None] * w[None]) / w.sum() ** 2
    k = w.expand(3, 1, 11, 11)
    f = lambda x: F.conv2d(x[None], k, padding=5, groups=3)[0]
    mu_a, mu_b = f(a), f(b)
    sa, sb, sab = f(a * a) - mu_a ** 2, f(b * b) - mu_b ** 2, f(a * b) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (sa + sb + c2))).mean()


def render_loss(gs, targets, res):
    """gs: concatenated Gaussians; targets: list of (c2w, rgb [3,res,res] in [0,1])."""
    means, quats, scales, opacity, col = gs
    loss = 0.0
    for c2w, img in targets:
        out, _, _ = splat_render(means, quats, scales, opacity, col, c2w, res, radius=2)
        loss = loss + (out - img).abs().mean() + 0.2 * (1 - ssim(out, img))
    return loss / len(targets)


def scale_reg(logs, lo=math.log(0.02), hi=math.log(12.0)):
    return (F.relu(lo - logs) + F.relu(logs - hi)).mean()


# ----------------------------------------------------------------------------- inference
@torch.no_grad()
def estimate_depth(model: Atlas5, head: Head3D, lat, c2w, rgb, conf_min=math.log(4.0), noise=None):
    """Depth and Gaussians for V posed views with the KV cache: the images first (block-causal),
    then one depth block per view; each finished depth block is cached for the next ones,
    with low-confidence pixels replaced by noise (context filtering, G.1.4).
    lat [V,128,g,g], c2w [V,4,4] scene units, rgb [V,3,res,res] in [-1,1].
    Returns log-depth [V,res,res], confidence logit [V,res,res], Gaussian params [V,G+1,res,res]."""
    V, dev = lat.shape[0], lat.device
    cam1 = torch.ones(1, dtype=torch.bool, device=dev)
    cat = lambda kvs: None if not kvs else [tuple(torch.cat([kv[l][j] for kv in kvs], 2) for j in (0, 1))
                                            for l in range(len(kvs[0]))]
    img_kv, dep_kv, out = [], [], []
    P, D = model.g ** 2, model.dim
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(V):
            img_kv.append(model.encode_view(lat[i:i + 1], c2w[i:i + 1], cam1, cat(img_kv)))
        mod1 = [a[:, None].expand(1, P, D) for a in model.modulation(torch.ones(1, device=dev))]
        mod0 = [a[:, None].expand(1, P, D) for a in model.modulation(torch.zeros(1, device=dev))]
        for i in range(V):
            rot, rice = model.view_attrs(c2w[i:i + 1], cam1)
            ctx = cat(img_kv + dep_kv)
            nz = torch.randn(1, 1, head.res, head.res, device=dev) if noise is None else noise[i:i + 1]
            h, _ = model._run(head.depth_in(patchify(nz, head.p)), mod1, rot, rice, ctx, False)
            lz, conf, gp = head.heads(h, rgb[i:i + 1].float())
            out.append((lz[0], conf[0], gp[0]))
            if i < V - 1:
                cached = torch.where(conf > conf_min, lz, torch.randn_like(lz))
                _, kv = model._run(head.depth_in(patchify(cached[:, None], head.p)), mod0, rot, rice, ctx, True)
                dep_kv.append(kv)
    return (torch.stack([o[0] for o in out]).float(), torch.stack([o[1] for o in out]).float(),
            torch.stack([o[2] for o in out]).float())
