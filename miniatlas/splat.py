"""A small differentiable Gaussian splatting renderer in plain PyTorch.

gsplat does not build on this machine (non-ASCII paths and a localised MSVC), so Atlas-3D
uses this instead. It implements the 3D Gaussian splatting image formation exactly for the
case it is used in, per-pixel Gaussians that cover a few pixels:

- each 3D Gaussian (mean, rotation, scale) is projected with the EWA approximation to a 2D
  Gaussian (mean, covariance) in the target camera;
- its footprint is truncated to a (2r+1) x (2r+1) pixel window around the projected mean;
- every (pixel, Gaussian) pair is sorted by depth per pixel and alpha-composited front to
  back, C = sum_i T_i a_i c_i with T_i = prod_{j<i} (1 - a_j).

Everything is ordinary tensor code, so gradients reach means, scales, rotations, opacities
and colours. Cost grows with (#Gaussians x window), fine at 128 x 128.
"""
import torch
import torch.nn.functional as F

from .camera import focal


def quat_to_rot(q):
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).view(*q.shape[:-1], 3, 3)


def render(means, quats, scales, opacity, colors, c2w, res, radius=3, bg=0.0, near=0.05):
    """Render N Gaussians into one camera.
    means [N,3] (world), quats [N,4] (w,x,y,z), scales [N,3], opacity [N] in (0,1), colors [N,3];
    c2w [4,4]. Returns image [3,res,res], alpha [res,res], depth [res,res] (alpha-weighted)."""
    dev = means.device
    f = focal(res)
    R, t = c2w[:3, :3], c2w[:3, 3]
    pc = (means - t) @ R                                         # camera space (x right, y down, z fwd)
    z = pc[:, 2]
    keep = z > near
    pc, z = pc[keep], z[keep]
    if pc.shape[0] == 0:
        return torch.full((3, res, res), bg, device=dev), torch.zeros(res, res, device=dev), torch.zeros(res, res, device=dev)
    Rg = quat_to_rot(quats[keep])
    S = scales[keep]
    cov = Rg @ torch.diag_embed(S * S) @ Rg.transpose(-1, -2)    # world covariance
    cov_c = R.T @ cov @ R                                        # camera covariance
    u = f * pc[:, 0] / z + res / 2
    v = f * pc[:, 1] / z + res / 2
    J = torch.zeros(pc.shape[0], 2, 3, device=dev)
    J[:, 0, 0] = f / z
    J[:, 0, 2] = -f * pc[:, 0] / (z * z)
    J[:, 1, 1] = f / z
    J[:, 1, 2] = -f * pc[:, 1] / (z * z)
    c2 = J @ cov_c @ J.transpose(-1, -2) + 0.3 * torch.eye(2, device=dev)   # + low-pass, as in 3DGS
    det = (c2[:, 0, 0] * c2[:, 1, 1] - c2[:, 0, 1] ** 2).clamp(min=1e-8)
    inv = torch.stack([c2[:, 1, 1], -c2[:, 0, 1], c2[:, 0, 0]], -1) / det[:, None]   # conic (a, b, c)

    # candidate pixels: a (2r+1)^2 window around every projected mean
    off = torch.arange(-radius, radius + 1, device=dev)
    oy, ox = torch.meshgrid(off, off, indexing="ij")
    px = (u.floor()[:, None] + ox.reshape(1, -1)).long()
    py = (v.floor()[:, None] + oy.reshape(1, -1)).long()
    dx = px.float() + 0.5 - u[:, None]
    dy = py.float() + 0.5 - v[:, None]
    power = -0.5 * (inv[:, 0:1] * dx * dx + 2 * inv[:, 1:2] * dx * dy + inv[:, 2:3] * dy * dy)
    alpha = (opacity[keep][:, None] * torch.exp(power)).clamp(max=0.99)
    ok = (px >= 0) & (px < res) & (py >= 0) & (py < res) & (alpha > 1 / 255)
    gi = torch.arange(pc.shape[0], device=dev)[:, None].expand_as(px)[ok]
    pix = (py * res + px)[ok]
    a = alpha[ok]
    zz = z[gi]
    # sort by pixel, then depth: combined key
    key = pix.double() * 1e4 + zz.double().clamp(max=9e3)
    order = torch.argsort(key)
    pix, a, gi, zz = pix[order], a[order], gi[order], zz[order]
    # exclusive transmittance within each pixel's run
    la = torch.log1p(-a)
    cs = torch.cumsum(la, 0)
    first = torch.ones_like(pix, dtype=torch.bool)
    first[1:] = pix[1:] != pix[:-1]
    start = torch.cummax(torch.where(first, torch.arange(len(pix), device=dev), torch.zeros_like(pix)), 0)[0]
    before = cs - la                                             # inclusive sum minus own term
    base = torch.where(start > 0, cs[(start - 1).clamp(min=0)], torch.zeros_like(cs))
    T = torch.exp(before - base)
    w = T * a
    col = colors[keep][gi]
    img = torch.zeros(res * res, 3, device=dev).index_add_(0, pix, w[:, None] * col)
    acc = torch.zeros(res * res, device=dev).index_add_(0, pix, w)
    dep = torch.zeros(res * res, device=dev).index_add_(0, pix, w * zz)
    img = img + (1 - acc[:, None]) * bg
    return img.T.reshape(3, res, res), acc.view(res, res), dep.view(res, res)
