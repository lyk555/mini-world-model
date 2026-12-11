"""The frozen FLUX.2 image autoencoder, as used by Atlas (report Sec. A.2).

An H x W image becomes an H/16 x W/16 grid of 128-channel latents: the VAE downsamples 8x to
32 channels, then 2 x 2 patches are folded into channels, and every channel is normalised
with the VAE's own batch-norm statistics. One latent pixel is one transformer token.

The weights are the VAE shipped in black-forest-labs/FLUX.2-klein-4B (Apache-2.0), stored in
runs/flux2_vae (config.json + diffusion_pytorch_model.safetensors).
"""
import torch

VAE_DIR = "runs/flux2_vae"
FACTOR = 16
Z_CH = 128


class FluxVAE:
    def __init__(self, path=VAE_DIR, device="cuda"):
        from diffusers import AutoencoderKLFlux2
        self.vae = AutoencoderKLFlux2.from_pretrained(path, torch_dtype=torch.float32).to(device).eval()
        self.vae.requires_grad_(False)
        bn = self.vae.bn
        self.mean = bn.running_mean.view(1, -1, 1, 1).to(device)
        self.std = torch.sqrt(bn.running_var.view(1, -1, 1, 1) + self.vae.config.batch_norm_eps).to(device)
        self.factor, self.z_ch, self.device = FACTOR, Z_CH, device

    @staticmethod
    def _patchify(z):
        B, C, H, W = z.shape
        return z.view(B, C, H // 2, 2, W // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(B, C * 4, H // 2, W // 2)

    @staticmethod
    def _unpatchify(z):
        B, C, H, W = z.shape
        return z.reshape(B, C // 4, 2, 2, H, W).permute(0, 1, 4, 2, 5, 3).reshape(B, C // 4, H * 2, W * 2)

    @torch.no_grad()
    def encode(self, rgb, chunk=4):      # GroupNorm runs in fp32: 16 images need 1 GB blocks
        """rgb [N,3,H,W] in [-1,1] -> normalised latents [N,128,H/16,W/16] (float32)."""
        out = []
        for i in range(0, rgb.shape[0], chunk):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = self.vae.encode(rgb[i:i + chunk]).latent_dist.mode()
            out.append((self._patchify(z.float()) - self.mean) / self.std)
        return torch.cat(out)

    @torch.no_grad()
    def decode(self, z, chunk=4):
        """normalised latents [N,128,h,w] -> rgb [N,3,16h,16w] in [-1,1] (float32, clamped)."""
        out = []
        for i in range(0, z.shape[0], chunk):
            y = self._unpatchify(z[i:i + chunk].float() * self.std + self.mean)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(self.vae.decode(y).sample.float().clamp(-1, 1))
        return torch.cat(out)
