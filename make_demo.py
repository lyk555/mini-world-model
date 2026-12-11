"""Render the demo video: scripted exploration sessions recorded frame by frame.

Each session starts from one photo of an unseen room (or from nothing in imagine mode),
looks around, walks, turns back, walks back to the start and looks around again, so the
video shows both novel-view generation and whether the world stays consistent.

    python make_demo.py --lang en --out assets/demo_en.mp4 --gif assets/demo_en.gif
    python make_demo.py --lang zh --out assets/demo.mp4 --gif assets/demo.gif
"""
import argparse
import math
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import imageio.v2 as imageio
import numpy as np
import pygame
import torch

import explore
from miniatlas.world import memory_cache

W, H, TOP = 768, 384, 40
BIG, SMALL = 384, 192

TEXT = {
    "zh": dict(gt="真实画面（模型看不到）", no_gt="想象模式：没有真实房间", cache="3D 缓存：已知内容", kv="KV 缓存：这一帧参考的视图",
               depth="生成的深度", gen="生成画面", start="起点", start_imagine="从零想象",
               spin="D  原地环顾一圈", walk="W  向前走", blocked="A  遇到障碍，左转", right="D  右转",
               turn_back="D  转身", walk_back="W  原路走回起点", spin_again="D  回到起点再环顾：检验一致性",
               done="完成", title_photo="场景 {k} · 一张照片 → 探索陌生房间", title_imagine="场景 {k} · 不给照片，凭空想象"),
    "en": dict(gt="ground truth (not seen)", no_gt="imagine mode: no room", cache="3D cache: what is known", kv="KV cache: views attended to",
               depth="generated depth", gen="generated view", start="start", start_imagine="imagining from nothing",
               spin="D  look around", walk="W  walk forward", blocked="A  blocked, turn left", right="D  turn right",
               turn_back="D  turn back", walk_back="W  walk back to the start", spin_again="D  back at start: same room?",
               done="done", title_photo="Scene {k} · one photo, unseen room",
               title_imagine="Scene {k} · no photo, imagined room"),
}
T = TEXT["zh"]


def surf(x, size):
    return explore.to_surface(x, size)


def side_panel(app, c2w):
    """What the model knows before generating the view at c2w: the reprojected 3D cache if
    the model uses one. Returns None for models without it (see `context_panel`)."""
    if not hasattr(app.model, "embed_cache"):
        return None
    return surf(memory_cache(app.model, app.mem, c2w)[0, :3], SMALL)


def context_panel(app):
    """v5 without a 3D cache: the views the last frame attended to in the KV cache."""
    s = pygame.Surface((SMALL, SMALL))
    s.fill((40, 40, 46))
    n = 4
    for k, i in enumerate(app.ctx_idx[:n * n]):
        s.blit(surf(app.mem.x[i][:3], SMALL // n), ((k % n) * (SMALL // n), (k // n) * (SMALL // n)))
    return s


class Recorder:
    def __init__(self, app, fonts):
        self.app, self.fonts, self.frames = app, fonts, []

    def frame(self, title, action, cache=None, hold=2, start=False):
        app = self.app
        s = pygame.Surface((W, H + TOP))
        s.fill((18, 18, 22))
        big, small = self.fonts
        s.blit(big.render(title, True, (240, 240, 240)), (10, 8))
        if action:
            t = big.render(action, True, (255, 210, 60))
            s.blit(t, (W - t.get_width() - 10, 8))
        s.blit(surf(app.cur[:3], BIG), (0, TOP))
        gt = None if app.args.imagine else surf(app.gt[:3], SMALL)
        panels = [((BIG, TOP), gt, T["gt"], T["no_gt"]),
                  ((BIG, TOP + SMALL), cache, T["cache" if hasattr(app.model, "embed_cache") else "kv"], ""),
                  ((BIG + SMALL, TOP + SMALL), surf(app.cur[3:], SMALL), T["depth"], "")]
        for (x, y), img, label, empty in panels:
            if img is None:
                pygame.draw.rect(s, (40, 40, 46), (x, y, SMALL, SMALL))
                s.blit(small.render(empty, True, (150, 150, 160)), (x + 14, y + SMALL // 2 - 8))
            else:
                s.blit(img, (x, y))
            s.blit(small.render(label, True, (255, 255, 255), (0, 0, 0)), (x + 4, y + SMALL - 20))
        m = pygame.Surface((explore.SIDE, explore.SIDE))
        app.draw_map(m, 0, 0)
        if cache is None and not start and not hasattr(app.model, "embed_cache"):
            s.blit(context_panel(app), (BIG, TOP + SMALL))
            s.blit(small.render(T["kv"], True, (255, 255, 255), (0, 0, 0)), (BIG + 4, TOP + 2 * SMALL - 20))
        s.blit(pygame.transform.smoothscale(m, (SMALL, SMALL)), (BIG + SMALL, TOP))
        s.blit(small.render(T["gen"], True, (255, 255, 255), (0, 0, 0)), (6, TOP + 6))
        a = pygame.surfarray.array3d(s).transpose(1, 0, 2)
        self.frames += [a] * hold

    def card(self, lines, seconds=1.6, fps=10):
        s = pygame.Surface((W, H + TOP))
        s.fill((18, 18, 22))
        big, small = self.fonts
        y = (H + TOP) // 2 - 22 * len(lines)
        for i, line in enumerate(lines):
            t = (big if i == 0 else small).render(line, True, (240, 240, 240) if i == 0 else (180, 180, 190))
            s.blit(t, ((W - t.get_width()) // 2, y))
            y += 44 if i == 0 else 28
        self.frames += [pygame.surfarray.array3d(s).transpose(1, 0, 2)] * int(seconds * fps)


def run_session(rec, title):
    app = rec.app
    dev = app.dev

    def act(turn=0, fwd=0, label=""):
        if fwd and not app.try_move(fwd, 0):
            return False
        app.yaw -= math.radians(15) * turn
        cache = side_panel(app, app.c2w())
        app.step()
        rec.frame(title, label, cache)
        return True

    rec.frame(title, T["start"] if not app.args.imagine else T["start_imagine"], None, hold=6, start=True)
    for _ in range(24):
        act(turn=1, label=T["spin"])
    path = [(app.pos.clone(), app.yaw)]
    for i in range(16):
        if not act(fwd=1, label=T["walk"]):
            for _ in range(3):
                act(turn=-1, label=T["blocked"])
            continue
        path.append((app.pos.clone(), app.yaw))
        if i == 7:
            for _ in range(3):
                act(turn=1, label=T["right"])
            path.append((app.pos.clone(), app.yaw))
    for _ in range(12):
        act(turn=1, label=T["turn_back"])
    for p, y in reversed(path[:-1]):          # retrace the path back to the start
        app.pos, app.yaw = p.clone(), y + math.pi
        cache = side_panel(app, app.c2w())
        app.step()
        rec.frame(title, T["walk_back"], cache)
    for _ in range(24):
        act(turn=1, label=T["spin_again"])
    rec.frame(title, T["done"], side_panel(app, app.c2w()), hold=10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=next(p for p in explore.DEFAULT_CKPTS if os.path.exists(p)))
    ap.add_argument("--seeds", type=int, nargs="+", default=[33, 58])
    ap.add_argument("--imagine_seed", type=int, default=6)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--out", default="assets/demo.mp4")
    ap.add_argument("--gif", default="assets/demo.gif")
    ap.add_argument("--lang", choices=["zh", "en"], default="zh")
    args = ap.parse_args()
    global T
    T = TEXT[args.lang]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    pygame.init()
    pygame.display.set_mode((1, 1))
    fonts = (pygame.font.SysFont("microsoftyahei", 22), pygame.font.SysFont("microsoftyahei", 15))
    frames, gif_frames = [], []
    sessions = [(s, False) for s in args.seeds] + [(args.imagine_seed, True)]
    for k, (seed, imagine) in enumerate(sessions):
        torch.manual_seed(seed)
        app = explore.App(argparse.Namespace(ckpt=args.ckpt, imagine=imagine, K=4, steps=args.steps, cfg=1.5))
        app.font = fonts[1]
        rec = Recorder(app, fonts)
        if imagine:
            title = T["title_imagine"].format(k=k + 1)
            rec.card([title, "No photo at all - the model imagines a room and keeps it consistent"])
        else:
            title = T["title_photo"].format(k=k + 1)
            rec.card([title, "One photo of an unseen room -> explore it; memory + 3D cache keep it consistent"])
        run_session(rec, title)
        frames += rec.frames
        if k == 0:
            gif_frames = rec.frames[::4]
        print(f"session {k + 1}/{len(sessions)}: {len(rec.frames)} frames", flush=True)

    imageio.mimwrite(args.out, frames, fps=10, codec="libx264", quality=8, macro_block_size=8)
    from PIL import Image
    imgs = [Image.fromarray(f).resize((W * 3 // 4, (H + TOP) * 3 // 4), Image.LANCZOS)
            .quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in gif_frames]
    imgs[0].save(args.gif, save_all=True, append_images=imgs[1:], duration=200, loop=0, optimize=True)
    print("saved", args.out, "and", args.gif)


if __name__ == "__main__":
    main()
