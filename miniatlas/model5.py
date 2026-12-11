"""v5: the Atlas network (report Sec. 3.1-3.2, App. A.1-A.3, B.1) at laptop scale.

A single-stream diffusion transformer over blocks. A block is either the scale anchors or one
view; a view is the 128-channel FLUX.2 latent grid, one token per latent pixel. Every token
carries up to four attributes, none of them as input features:

- noise level t      adaLN modulation (scale, shift, gate), computed once and shared by all
                     layers (adaLN-single without per-layer offsets). Anchors: no modulation.
- position, time     RoPE on 108 of the 128 channels of every head: 28 for the timestamp,
                     40 for the row, 40 for the column, counted from the image centre.
- ray frame          RICE on the other 20 channels: every token has the pose T of its own
                     ray (origin at the camera centre, z along the ray, x = y_down x ray);
                     queries x T^-1, keys x T^T, values x T^T and outputs x T^-T (the GTA
                     "v-transform"), so attention depends on relative ray poses only.
                     A missing camera: queries unchanged, keys and values x S = diag(1,1,1,-1).

Layers are parallel (attention and a SwiGLU feedforward read one joint projection), use GQA
with QK-norm, no biases, RMSNorm without learned scale, and a residual of
h' = sqrt(1 - 2/L) h + sqrt(2/L) gate * RMSNorm(o). Layers alternate between global
(block-causal) and local (own block only) attention, the first one global. The network
predicts the clean latent (x-prediction) with a plain linear output layer.

Teacher forcing (B.1): a training sequence holds the anchors, the clean copies of views
1..V-1 and the noisy copies of views 1..V. A clean copy attends to the anchors and the clean
copies up to itself; a noisy copy to the anchors, the clean copies before it and itself.

Laptop scale: width 512, 12 layers, 4 query heads and 2 key/value heads of 128 channels.
No text encoder (our scenes have no captions).
"""
import os
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from .camera import cam_dirs, focal

D_HEAD = 128
N_T, N_R, N_C, N_RICE = 28, 40, 40, 20     # channels per head (Tab. A1)
ROPE_BASE = 1e4


# ----------------------------------------------------------------------------- encodings
def rope_angles(t, r, c):
    """Timestamps t, rows r, columns c [...] -> rotation angles [..., 54] (one per channel pair)."""
    out = []
    for p, n in ((t, N_T // 2), (r, N_R // 2), (c, N_C // 2)):
        w = ROPE_BASE ** (-torch.arange(n, device=p.device, dtype=torch.float32) / n)
        out.append(p.float()[..., None] * w)
    return torch.cat(out, -1)


def apply_rope(x, cos, sin):
    """x [...,108]: rotate channel pairs (0,1), (2,3), ... by the angles."""
    a, b = x[..., 0::2].float(), x[..., 1::2].float()
    return torch.stack([a * cos - b * sin, a * sin + b * cos], -1).flatten(-2)


def ray_frames(c2w, dirs):
    """World-from-ray transforms T [...,P,4,4] for camera-space ray directions dirs [...,P,3]
    (z forward, y down) of cameras c2w [...,4,4]."""
    d = F.normalize(dirs.float(), dim=-1)
    down = torch.zeros_like(d)
    down[..., 1] = 1
    x = F.normalize(torch.cross(down, d, dim=-1), dim=-1)
    R = c2w[..., None, :3, :3].float() @ torch.stack([x, torch.cross(d, x, dim=-1), d], -1)
    T = torch.zeros(*R.shape[:-2], 4, 4, device=R.device)
    T[..., :3, :3] = R
    T[..., :3, 3] = c2w[..., None, :3, 3].float()
    T[..., 3, 3] = 1
    return T


def rice_maps(T, cam):
    """Per-token right-multiplication maps for RICE: (q, k, v, o) each [...,4,4].
    T [...,P,4,4]; cam [...] bool (False = null camera), broadcast over P."""
    R, t = T[..., :3, :3], T[..., :3, 3]
    Ti = torch.zeros_like(T)                                  # rigid inverse
    Ti[..., :3, :3] = R.transpose(-1, -2)
    Ti[..., :3, 3] = -(R.transpose(-1, -2) @ t[..., None])[..., 0]
    Ti[..., 3, 3] = 1
    Mq, Mk, Mo = Ti, T.transpose(-1, -2), Ti.transpose(-1, -2)
    S = torch.diag(torch.tensor([1.0, 1.0, 1.0, -1.0], device=T.device))
    I = torch.eye(4, device=T.device)
    c = cam[..., None, None]
    return (torch.where(c, Mq, I), torch.where(c, Mk, S), torch.where(c, Mk, S), torch.where(c, Mo, I))


def apply_rice(x, M):
    """x [N,H,L,128]: the last 20 channels (5 groups of 4) of every head times M [N,L,4,4]."""
    r = x[..., -N_RICE:].float().unflatten(-1, (N_RICE // 4, 4))
    r = torch.einsum("nhlgi,nlij->nhlgj", r, M)
    return torch.cat([x[..., :-N_RICE].float(), r.flatten(-2)], -1).to(x.dtype)


def sinusoid(x, n, lo, hi):
    """Sinusoidal features of x [...]: n/2 log-spaced frequencies in [lo, hi] -> [..., n]."""
    w = torch.exp(torch.linspace(math.log(lo), math.log(hi), n // 2, device=x.device))
    a = x.float()[..., None] * w
    return torch.cat([torch.cos(a), torch.sin(a)], -1)


def rms(x, eps=1e-6):
    return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


# ----------------------------------------------------------------------------- the network
class Layer(nn.Module):
    def __init__(self, dim, hq, hkv, L, glob):
        super().__init__()
        self.hq, self.hkv, self.glob, self.dim = hq, hkv, glob, dim
        self.ff = 3 * dim
        self.w_in = nn.Linear(dim, (hq + 2 * hkv) * D_HEAD + 2 * self.ff, bias=False)
        self.w_attn = nn.Linear(hq * D_HEAD, dim, bias=False)
        self.w_ff = nn.Linear(self.ff, dim, bias=False)
        self.a, self.b = math.sqrt(1 - 2 / L), math.sqrt(2 / L)
        with torch.no_grad():
            self.w_in.weight[:hq * D_HEAD].zero_()        # zero-init the query projection

    def project(self, h, mod, rot, rice):
        """h [N,L,D], mod (gamma, beta, alpha) [N,L,D], rot (cos, sin) [N,L,54], rice maps
        [N,L,4,4] -> q [N,Hq,L,dh], k, v [N,Hkv,L,dh] (positions and cameras applied), ff [N,L,ff]."""
        N, L, _ = h.shape
        hb = rms(h) * mod[0] + mod[1]
        q, k, v, f1, f2 = self.w_in(hb).split([self.hq * D_HEAD, self.hkv * D_HEAD, self.hkv * D_HEAD,
                                               self.ff, self.ff], -1)
        q = rms(q.reshape(N, L, self.hq, D_HEAD)).transpose(1, 2)
        k = rms(k.reshape(N, L, self.hkv, D_HEAD)).transpose(1, 2)
        v = v.reshape(N, L, self.hkv, D_HEAD).transpose(1, 2)
        cos, sin = rot[0][:, None], rot[1][:, None]
        nr = N_T + N_R + N_C
        with torch.autocast("cuda", enabled=False):
            q = torch.cat([apply_rope(q[..., :nr], cos, sin), q[..., nr:].float()], -1)
            k = torch.cat([apply_rope(k[..., :nr], cos, sin), k[..., nr:].float()], -1)
            q, k, v = apply_rice(q, rice[0]), apply_rice(k, rice[1]), apply_rice(v.float(), rice[2])
        dt = f1.dtype
        return q.to(dt), k.to(dt), v.to(dt), f1 * F.silu(f2)

    def finish(self, h, attn, ff, mod, rice_o):
        """attn [N,Hq,L,dh] (attention output), ff [N,L,ff] -> new hidden state."""
        N, _, L, _ = attn.shape
        with torch.autocast("cuda", enabled=False):
            attn = apply_rice(attn.float(), rice_o)
        o = self.w_attn(attn.transpose(1, 2).reshape(N, L, -1).to(ff.dtype)) + self.w_ff(ff)
        return self.a * h + self.b * mod[2] * rms(o)


def attend(q, k, v, scale, mask=None):
    if mask is not None and not isinstance(mask, torch.Tensor):          # a flex-attention BlockMask
        return _flex(q, k, v, block_mask=mask, scale=scale, enable_gqa=True)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale, enable_gqa=True)


try:
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    _flex = torch.compile(flex_attention, dynamic=False)
    # one compiled kernel per (sequence length, grad mode): rollouts and distillation see many
    # lengths; past the default limit of 8 dynamo falls back to the dense eager kernel (OOM on 8 GB)
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 128)
    torch._dynamo.config.accumulated_recompile_limit = max(torch._dynamo.config.accumulated_recompile_limit, 1024)
except Exception:                                                        # pragma: no cover
    create_block_mask = None


class Atlas5(nn.Module):
    def __init__(self, z_ch=128, dim=512, depth=12, hq=4, hkv=2, tau=None, res=256, factor=16):
        super().__init__()
        self.config = dict(z_ch=z_ch, dim=dim, depth=depth, hq=hq, hkv=hkv, tau=tau, res=res, factor=factor)
        self.z_ch, self.dim, self.res, self.factor = z_ch, dim, res, factor
        self.g = res // factor                            # latent grid side
        self.scale = (math.sqrt(D_HEAD) if tau is None else tau) / D_HEAD    # logit = tau/dh q.k
        self.embed = nn.Linear(z_ch, dim, bias=False)
        self.t_mlp = nn.Sequential(nn.Linear(256, dim, bias=False), nn.SiLU(), nn.Linear(dim, dim, bias=False),
                                   nn.SiLU())
        self.t_mod = nn.Linear(dim, 3 * dim, bias=False)
        nn.init.zeros_(self.t_mod.weight)
        self.anchor = nn.Sequential(nn.Linear(64, dim, bias=False), nn.SiLU(), nn.Linear(dim, dim, bias=False))
        self.layers = nn.ModuleList([Layer(dim, hq, hkv, depth, glob=(i % 2 == 0)) for i in range(depth)])
        self.out = nn.Linear(dim, z_ch, bias=False)
        nn.init.zeros_(self.out.weight)

    # ------------------------------------------------------------------ token attributes
    def modulation(self, t):
        """Noise levels t [...] -> (gamma, beta, alpha) each [..., D]."""
        e = self.t_mlp(sinusoid(1000 * t, 256, 1e-4, 1.0))
        m1, m2, m3 = self.t_mod(e).chunk(3, -1)
        return 1 + torch.tanh(m1), m2, torch.tanh(m3)

    def view_attrs(self, c2w, cam):
        """Per-token RoPE angles and RICE maps of views. c2w [N,4,4], cam [N] ->
        (cos, sin) [N,P,54], rice maps 4 x [N,P,4,4]."""
        g, dev = self.g, c2w.device
        c = torch.arange(g, device=dev) + 0.5 - g / 2
        rr, cc = torch.meshgrid(c, c, indexing="ij")
        ang = rope_angles(torch.zeros_like(rr), rr, cc).reshape(1, g * g, -1).expand(c2w.shape[0], -1, -1)
        T = ray_frames(c2w, cam_dirs(g, g, dev).reshape(1, g * g, 3))
        return (ang.cos(), ang.sin()), rice_maps(T, cam[:, None])

    def anchor_attrs(self, uv, c2w, cam):
        """Anchors at pixels uv [N,A,2] (x, y in a res x res image) of cameras c2w [N,A,4,4]."""
        f = focal(self.res)
        dirs = torch.cat([(uv - self.res / 2) / f, torch.ones_like(uv[..., :1])], -1)
        pos = uv / self.factor - self.g / 2
        ang = rope_angles(torch.zeros_like(pos[..., 0]), pos[..., 1], pos[..., 0])
        T = ray_frames(c2w, dirs[..., None, :])[..., 0, :, :]
        return (ang.cos(), ang.sin()), rice_maps(T, cam[:, None])

    def anchor_tokens(self, a_z, a_uv, a_c2w, cam):
        h = self.anchor(sinusoid(torch.log(a_z.clamp(min=1e-3)), 64, 0.05, 50.0))
        one = torch.ones_like(h)
        return h, (one, torch.zeros_like(h), one), self.anchor_attrs(a_uv, a_c2w, cam)

    # ------------------------------------------------------------------ training (teacher forcing)
    def forward(self, z, t, x, c2w, cam, a_z=None, a_uv=None, a_view=None, a_mask=None):
        """z [B,V,C,g,g] noisy views at levels t [B,V]; x [B,V,C,g,g] clean views; c2w [B,V,4,4];
        cam [B] bool; anchors: a_z, a_view [B,A], a_uv [B,A,2], a_mask [B,A]. -> x-prediction."""
        B, V, C, g, _ = z.shape
        P, D, dev = g * g, self.dim, z.device
        Vc = V - 1                                                       # clean copies
        tok = lambda a: a.flatten(3).transpose(2, 3)                     # [B,V,P,C]
        hn = self.embed(tok(z)).reshape(B, V * P, D)
        hc = self.embed(tok(x[:, :Vc])).reshape(B, Vc * P, D)
        mn = [m[:, :, None].expand(B, V, P, D).reshape(B, V * P, D) for m in self.modulation(t)]
        mc = [m[:, None].expand(B, Vc * P, D) for m in self.modulation(torch.zeros(1, device=dev))]
        rot, rmap = self.view_attrs(c2w.reshape(B * V, 4, 4), cam.repeat_interleave(V))
        rot_v = [r.reshape(B, V * P, -1) for r in rot]
        rice_v = [m.reshape(B, V * P, 4, 4) for m in rmap]
        cut = lambda a: a[:, :Vc * P]
        A = 0 if a_z is None else a_z.shape[1]
        parts_h, parts_m = [hc, hn], [mc, mn]
        parts_rot = [[cut(r) for r in rot_v], rot_v]
        parts_rice = [[cut(m) for m in rice_v], rice_v]
        if A:
            a_c2w = torch.gather(c2w, 1, a_view[..., None, None].expand(B, A, 4, 4))
            ha, ma, (arot, arice) = self.anchor_tokens(a_z, a_uv, a_c2w, cam)
            parts_h.insert(0, ha)
            parts_m.insert(0, ma)
            parts_rot.insert(0, arot)
            parts_rice.insert(0, arice)
        h = torch.cat(parts_h, 1)
        mod = [torch.cat([p[i] for p in parts_m], 1) for i in range(3)]
        rot = [torch.cat([p[i] for p in parts_rot], 1) for i in range(2)]
        rice = [torch.cat([p[i] for p in parts_rice], 1) for i in range(4)]
        g_mask, l_mask = self.tf_masks(V, P, A, a_mask, dev)
        h = self.stack(h, mod, rot, rice, g_mask, l_mask)
        y = self.out(h[:, -V * P:]).float()
        return y.reshape(B, V, P, C).transpose(2, 3).reshape(B, V, C, g, g)

    def stack(self, h, mod, rot, rice, g_mask, l_mask):
        """All layers over a token sequence with the given global / local attention masks."""
        ckpt = self.training and torch.is_grad_enabled() and os.environ.get("MWM_CKPT", "0") == "1"
        for layer in self.layers:
            mask = g_mask if layer.glob else l_mask
            if ckpt:   # activation checkpointing: recompute each layer in backward (32-view phase on 8 GB)
                h = torch.utils.checkpoint.checkpoint(self._layer, layer, h, mod, rot, rice, mask, use_reentrant=False)
            else:
                h = self._layer(layer, h, mod, rot, rice, mask)
        return h

    def _layer(self, layer, h, mod, rot, rice, mask):
        q, k, v, ff = layer.project(h, mod, rot, rice)
        return layer.finish(h, attend(q, k, v, self.scale, mask), ff, mod, rice[3])

    @staticmethod
    def tf_masks(V, P, A, a_mask, dev):
        """Teacher-forcing masks; flex-attention BlockMasks when available (they skip the empty
        blocks of the mask, which is mostly empty), dense boolean masks otherwise."""
        L = A + (2 * V - 1) * P
        if create_block_mask is not None and torch.device(dev).type == "cuda" and L >= 1024:
            return Atlas5.tf_block_masks(V, P, A, a_mask, dev)
        return Atlas5.tf_dense_masks(V, P, A, a_mask, dev)

    @staticmethod
    def _blocks(V, P, A, dev):
        Vc = V - 1
        return torch.cat([torch.zeros(A, device=dev, dtype=torch.long),
                          torch.arange(1, Vc + 1, device=dev).repeat_interleave(P),
                          -torch.arange(1, V + 1, device=dev).repeat_interleave(P)])

    @staticmethod
    def tf_block_masks(V, P, A, a_mask, dev):
        blk = Atlas5._blocks(V, P, A, dev)
        L = blk.shape[0]
        B = 1 if a_mask is None else a_mask.shape[0]
        real = torch.ones(B, L, dtype=torch.bool, device=dev)
        if A:
            real[:, :A] = a_mask

        def glob(b, h, q, k):
            bq, bk = blk[q], blk[k]
            ok = ((bq > 0) & (bk > 0) & (bk <= bq)) | ((bq < 0) & (bk > 0) & (bk < -bq)) | (bq == bk)
            ok = (ok | (bk == 0)) & ~((bq == 0) & (bk != 0))
            return (ok & real[b, k]) | (q == k)

        def loc(b, h, q, k):
            return ((blk[q] == blk[k]) & real[b, k]) | (q == k)

        return (create_block_mask(glob, B, None, L, L, device=dev, _compile=True),
                create_block_mask(loc, B, None, L, L, device=dev, _compile=True))

    @staticmethod
    def tf_dense_masks(V, P, A, a_mask, dev):
        """Teacher-forcing masks (True = may attend) for [anchors, clean 1..V-1, noisy 1..V]."""
        # block ids: anchors 0, clean copy of view i -> i (1-based), noisy copy of view i -> -i
        blk = Atlas5._blocks(V, P, A, dev)
        kq, kk = blk[:, None], blk[None]
        clean_k = kk > 0
        g_mask = ((kq > 0) & clean_k & (kk <= kq)) | ((kq < 0) & clean_k & (kk < -kq)) | (kq == kk)
        g_mask = (g_mask | (kk == 0)) & ~((kq == 0) & (kk != 0))      # all see the anchors; anchors only themselves
        l_mask = kq == kk
        if A:
            L = blk.shape[0]
            real = torch.cat([a_mask, torch.ones(a_mask.shape[0], L - A, dtype=torch.bool, device=dev)], 1)
            diag = torch.eye(L, dtype=torch.bool, device=dev)
            g_mask = ((g_mask[None] & real[:, None]) | diag[None])[:, None]   # padded anchors are never keys
            l_mask = ((l_mask[None] & real[:, None]) | diag[None])[:, None]
        return g_mask, l_mask

    # ------------------------------------------------------------------ inference (KV cache)
    def _run(self, h, mod, rot, rice, ctx, keep):
        """Run blocks of tokens h [N,L,D] through the network. ctx: per global layer (K, V) of
        the blocks they may attend to, [N,Hkv,Lc,dh] (or None). Returns the output hidden
        state and, if keep, the blocks' own (k, v) for every global layer."""
        kv, gi = [], 0
        for layer in self.layers:
            q, k, v, ff = layer.project(h, mod, rot, rice)
            if layer.glob:
                if keep:
                    kv.append((k, v))
                if ctx is not None:
                    k, v = torch.cat([ctx[gi][0], k], 2), torch.cat([ctx[gi][1], v], 2)
                gi += 1
            h = layer.finish(h, attend(q, k, v, self.scale), ff, mod, rice[3])
        return h, kv

    def _view_tokens(self, z, t, c2w, cam):
        N, P = z.shape[0], self.g ** 2
        h = self.embed(z.flatten(2).transpose(1, 2))
        mod = [m[:, None].expand(N, P, -1) for m in self.modulation(t)]
        rot, rice = self.view_attrs(c2w.reshape(N, 4, 4), cam.reshape(N))
        return h, mod, rot, rice

    @torch.no_grad()
    def encode_anchors(self, a_z, a_uv, a_c2w, cam):
        """Anchors a_z [1,A], a_uv [1,A,2], a_c2w [1,A,4,4] -> keys/values for every global layer."""
        h, mod, (rot, rice) = self.anchor_tokens(a_z, a_uv, a_c2w, cam)
        return self._run(h, mod, rot, rice, None, True)[1]

    @torch.no_grad()
    def encode_view(self, x, c2w, cam, ctx=None):
        """A finished (clean) view x [1,C,g,g] -> its keys/values for every global layer."""
        h, mod, rot, rice = self._view_tokens(x, torch.zeros(x.shape[0], device=x.device), c2w, cam)
        return self._run(h, mod, rot, rice, ctx, True)[1]

    @torch.no_grad()
    def denoise(self, z, t, c2w, cam, ctx=None):
        """x-prediction for noisy views z [N,C,g,g] at levels t [N], given cached context."""
        h, mod, rot, rice = self._view_tokens(z, t, c2w, cam)
        h, _ = self._run(h, mod, rot, rice, ctx, False)
        N, C, g = z.shape[0], self.z_ch, self.g
        return self.out(h).float().transpose(1, 2).reshape(N, C, g, g)
