"""v5 objective and teacher-forced sampling (Atlas report Sec. 3.1, B.1).

Rectified flow z_t = (1 - t) x + t eps. The network predicts the clean view x_hat, the
velocity is v_hat = (z_t - x_hat) / t, and the loss is the velocity MSE
    || x - x_hat ||^2 / (n d_z max(t, t_min)^2),   t_min = .05,
averaged over the tokens of a view first, then over views. Every view has its own noise
level t = sigmoid(mu(n) + N(0, 1)), mu(n) = 1.1 + ln(n / 256) / 2, and t = 1 with p = .1.
"""
import math

import torch

T_MIN = 0.05


def mu(n_tokens):
    return 1.1 + 0.5 * math.log(n_tokens / 256)


def sample_t(B, V, n_tokens, p_t1, device):
    t = torch.sigmoid(mu(n_tokens) + torch.randn(B, V, device=device))
    return torch.where(torch.rand(B, V, device=device) < p_t1, torch.ones_like(t), t)


def anchor_kw(batch):
    return {k: batch[k] for k in ("a_z", "a_uv", "a_view", "a_mask") if k in batch}


def tf_loss(model, batch, p_t1=0.1):
    x = batch["x"]
    B, V, C, g, _ = x.shape
    t = sample_t(B, V, g * g, p_t1, x.device)
    tt = t[..., None, None, None]
    z = (1 - tt) * x + tt * torch.randn_like(x)
    xh = model(z, t, x, batch["c2w"], batch["cam"], **anchor_kw(batch))
    per_view = (x - xh.float()).pow(2).mean((2, 3, 4)) / t.clamp(min=T_MIN).pow(2)
    return per_view.mean()


@torch.no_grad()
def tf_sample(model, batch, steps=25, cfg=2.5, generator=None, one_shot=False):
    """Sample every view of every sequence at once, each given the *true* earlier views
    (teacher-forced), with camera guidance (cond: posed, uncond: null cameras).
    one_shot: a single prediction from pure noise (t = 1) instead."""
    x = batch["x"]
    B, V = x.shape[:2]
    z = torch.randn(x.shape, device=x.device, generator=generator)
    no_cam = torch.zeros_like(batch["cam"])
    kw = anchor_kw(batch)

    def pred(z, t):
        tt = t.expand(B, V)
        xc = model(z, tt, x, batch["c2w"], batch["cam"], **kw).float()
        if cfg == 1.0:
            return xc
        xu = model(z, tt, x, batch["c2w"], no_cam, **kw).float()
        return xu + cfg * (xc - xu)

    if one_shot:
        return pred(z, torch.ones(1, device=x.device))
    ts = torch.linspace(1, 0, steps + 1, device=x.device)
    for i in range(steps):
        xh = pred(z, ts[i])
        z = z + (ts[i + 1] - ts[i]) * (z - xh) / ts[i]
    return z
