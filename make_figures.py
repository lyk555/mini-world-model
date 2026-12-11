"""Figures for the README: training curves and rollout PSNR.

    python make_figures.py --evals outputs/evals --lang en
    python make_figures.py --evals outputs/evals --lang zh

`--evals` holds rollout.py outputs named <run>_s<seed>_in<photos>/psnr.json for the runs
latent128 (v2), latent128_sf (v3), latent128_cache (v4) and v5 (plus the v5 ablations
v5window, v5noanchor, v5p1, v5p2; see run_v5_evals.sh).
"""
import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
V2, V3, V4, V5 = "#2a78d6", "#eb6834", "#1baf7a", "#f2a600"   # categorical slots 1-4
VAR, VAR2 = "#ee7fac", "#008a17"                                # slots 5-6 (v5 ablations)
RUNS = [("latent128", V2), ("latent128_sf", V3), ("latent128_cache", V4), ("v5", V5)]

TEXT = {
    "en": dict(
        names={"latent128": "v2  latent 128px", "latent128_sf": "v3  + self-forcing", "latent128_cache": "v4  + 3D cache",
               "v5": "v5  Atlas architecture"},
        ae_title="Autoencoder: reconstruction quality", ae_y="PSNR (dB)", step="training step",
        wm_title="World model: training loss (smoothed)", wm_y="rectified-flow loss (log scale)",
        base="base training", ft_note="fine-tunes start from the v2 checkpoint",
        ro_title="PSNR along the rollout, mean of 6 unseen rooms", ro_y="PSNR (dB)", frame="frame",
        photos={1: "given 1 photo", 3: "given 3 photos"},
        phases={"spin": "spin 360°", "walk": "walk", "return": "walk back"},
        bar_title="Mean PSNR per phase", bar_y="PSNR (dB)"),
    "zh": dict(
        names={"latent128": "v2  潜空间 128px", "latent128_sf": "v3  + self-forcing", "latent128_cache": "v4  + 3D 缓存",
               "v5": "v5  Atlas 架构"},
        ae_title="自编码器：重建质量", ae_y="PSNR (dB)", step="训练步数",
        wm_title="世界模型：训练损失（平滑）", wm_y="rectified flow 损失（对数坐标）",
        base="基础训练", ft_note="两个微调都从 v2 的权重开始",
        ro_title="漫游过程中逐帧的 PSNR（6 个没见过的房间平均）", ro_y="PSNR (dB)", frame="帧",
        photos={1: "给 1 张照片", 3: "给 3 张照片"},
        phases={"spin": "原地转一圈", "walk": "往前走", "return": "原路返回"},
        bar_title="各阶段平均 PSNR", bar_y="PSNR (dB)"),
}


def style(lang):
    plt.rcParams.update({
        "font.family": ["Microsoft YaHei", "DejaVu Sans"] if lang == "zh" else ["Segoe UI", "DejaVu Sans"],
        "font.size": 10.5, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE, "legend.frameon": False, "legend.labelcolor": INK, "savefig.dpi": 160,
    })


def read_log(path, key):
    steps, vals = [], []
    for line in open(path, encoding="utf-8", errors="ignore"):
        m = re.match(r"step\s+(\d+) \|.*?" + key + r"\s+([\d.]+)", line)
        if m:
            steps.append(int(m.group(1)))
            vals.append(float(m.group(2)))
    return np.array(steps), np.array(vals)


def ema(x, a=0.9):
    out, s = [], x[0]
    for v in x:
        s = a * s + (1 - a) * v
        out.append(s)
    return np.array(out)


def training_curves(T, out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw=dict(width_ratios=[1, 1.5]))
    s, p = read_log("runs/ae128/train.log", "psnr")
    a1.plot(s, ema(p, 0.6), color=V2, lw=2)
    a1.set(title=T["ae_title"], xlabel=T["step"], ylabel=T["ae_y"])

    s, l = read_log("runs/latent128/train.log", "loss")
    a2.plot(s, l, color=V2, lw=0.8, alpha=0.25)
    a2.plot(s, ema(l), color=V2, lw=2, label=T["names"]["latent128"] + f" ({T['base']})")
    for run, color in RUNS[1:]:
        s2, l2 = read_log(f"runs/{run}/train.log", "loss")
        s2 = s2 + 30000
        a2.plot(s2, l2, color=color, lw=0.8, alpha=0.25)
        a2.plot(s2, ema(l2), color=color, lw=2, label=T["names"][run])
    a2.axvline(30000, color=INK2, lw=1, ls=(0, (3, 3)))
    a2.text(30600, 1.2, T["ft_note"], color=INK2, fontsize=9, va="top")
    a2.set_yscale("log")
    a2.set(title=T["wm_title"], xlabel=T["step"], ylabel=T["wm_y"])
    a2.legend(loc="upper left", bbox_to_anchor=(0.2, 1.0), fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def load_evals(root):
    data = {}
    for run, _ in RUNS:
        for n in (1, 3):
            curves = []
            for f in sorted(glob.glob(os.path.join(root, f"{run}_s*_in{n}", "psnr.json"))):
                curves.append(json.load(open(f)))
            if curves:
                data[(run, n)] = curves
    return data


def rollout_psnr(T, data, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    for ax, n in zip(axes, (1, 3)):
        phases = [r["phase"] for r in data[("latent128", n)][0]]
        bounds, start = [], 0
        for i in range(1, len(phases) + 1):
            if i == len(phases) or phases[i] != phases[start]:
                bounds.append((phases[start], start, i))
                start = i
        for k, (ph, a, b) in enumerate(bounds):
            if k % 2 == 0:
                ax.axvspan(a - 0.5, b - 0.5, color="#f1f0ec", zorder=0, lw=0)
            ax.text((a + b) / 2, 1.0, T["phases"][ph], transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", color=INK2, fontsize=9)
        for run, color in RUNS:
            m = np.mean([[r["psnr"] for r in c] for c in data[(run, n)]], 0)
            sm = np.convolve(np.pad(m, 3, mode="edge"), np.ones(7) / 7, mode="valid")
            ax.plot(np.arange(len(sm)), sm, color=color, lw=2, label=T["names"][run])
        ax.set_xlim(-1, len(phases))
        ax.set_title(T["photos"][n], pad=18)
        ax.set_xlabel(T["frame"])
    axes[0].set_ylabel(T["ro_y"])
    axes[0].legend(loc="upper right", fontsize=9)
    fig.suptitle(T["ro_title"], x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def phase_bars(T, data, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), sharey=True)
    order = ["spin", "walk", "return"]
    w = 0.8 / len(RUNS)
    for ax, n in zip(axes, (1, 3)):
        for j, (run, color) in enumerate(RUNS):
            means = []
            for ph in order:
                vals = [r["psnr"] for c in data[(run, n)] for r in c if r["phase"] == ph]
                means.append(np.mean(vals))
            x = np.arange(3) + (j - (len(RUNS) - 1) / 2) * w
            ax.bar(x, means, w, color=color, edgecolor=SURFACE, linewidth=2, label=T["names"][run], zorder=2)
            for xi, v in zip(x, means):
                ax.text(xi, v + 0.15, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, color=INK)
        ax.set_xticks(np.arange(3), [T["phases"][p] for p in order])
        ax.set_ylim(10, 21.5)
        ax.grid(axis="x", visible=False)
        ax.set_title(T["photos"][n])
    axes[0].set_ylabel(T["bar_y"])
    axes[0].legend(loc="upper left", fontsize=8.5, ncol=2)
    fig.suptitle(T["bar_title"], x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


# ------------------------------------------------------------------------------------------ v5
V5TEXT = {
    "en": dict(
        phases=["0  single image", "1  16 views", "2  + scale anchors", "3  32 views"],
        loss_title="v5 training loss through the four phases (smoothed)", loss_y="flow loss (x-prediction, weighted)",
        prev_title="Preview PSNR on fixed held-out sequences", prev_y="PSNR (dB)",
        sampled="50-step sampling", oneshot="one-step prediction from pure noise",
        hours="h on the laptop GPU",
        ctx_title="More context, better views (teacher forcing, end of training)", ctx_x="views already in the context",
        kv_title="Time to generate one view (50 steps, camera guidance)", kv_x="views in the context",
        kv_y="ms per view (log scale)", kv="v5 with KV cache", no_kv="v5 recomputing the context",
        v4="v4 (4 retrieved views, 25 steps)",
        abl_title="Ablations, 1 photo, mean of 6 unseen rooms",
        abl={"v5": "hierarchical (default)", "v5window": "sliding window", "v5noanchor": "no scale anchors"},
        ph_title="v5 after each training phase, 1 photo", ph_names={"v5p1": "after phase 1", "v5p2": "after phase 2", "v5": "after phase 3"},
        step="training step (all phases)"),
    "zh": dict(
        phases=["0  单张图", "1  16 个视角", "2  + 尺度锚点", "3  32 个视角"],
        loss_title="v5 四个阶段的训练损失（平滑）", loss_y="flow 损失（x 预测，加权）",
        prev_title="固定验证序列上的预览 PSNR", prev_y="PSNR (dB)",
        sampled="50 步采样", oneshot="从纯噪声一步预测",
        hours="小时（笔记本 GPU）",
        ctx_title="上下文越多，画得越准（教师强制，训练结束时）", ctx_x="上下文里已有的视角数",
        kv_title="生成一个视角的时间（50 步，相机引导）", kv_x="上下文视角数",
        kv_y="毫秒 / 视角（对数坐标）", kv="v5 用 KV 缓存", no_kv="v5 每步重算上下文",
        v4="v4（检索 4 张，25 步）",
        abl_title="消融实验：给 1 张照片，6 个没见过的房间平均",
        abl={"v5": "分层生成（默认）", "v5window": "滑动窗口", "v5noanchor": "不用尺度锚点"},
        ph_title="每个训练阶段结束时的 v5，给 1 张照片", ph_names={"v5p1": "阶段 1 后", "v5p2": "阶段 2 后", "v5": "阶段 3 后"},
        step="训练步数（各阶段连续计）"),
}
V5_RUNS = ["runs/v5_p0", "runs/v5_p1", "runs/v5_p2", "runs/v5"]


def v5_log(path):
    """step -> loss of one phase; a resumed run overwrites the steps it repeats."""
    d = {}
    for line in open(path, encoding="utf-8", errors="ignore"):
        m = re.match(r"step\s+(\d+) \| loss\s+([\d.]+)", line)
        if m:
            d[int(m.group(1))] = float(m.group(2))
    k = sorted(d)
    return np.array(k), np.array([d[i] for i in k])


def v5_metrics(path):
    d = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        d[r["step"]] = r
    return [d[k] for k in sorted(d)]


def v5_training(T, V, out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.9))
    off, bounds, hours = 0, [], 0.0
    for k, run in enumerate(V5_RUNS):
        if not os.path.exists(f"{run}/train.log"):
            continue
        s, l = v5_log(f"{run}/train.log")
        a1.plot(s + off, l, color=V5, lw=0.7, alpha=0.25)
        k_ = min(15, len(l))
        sm = np.convolve(np.pad(l, k_ // 2, mode="edge"), np.ones(k_) / k_, mode="valid")[:len(l)]
        a1.plot(s + off, sm, color=V5, lw=2)
        ms = v5_metrics(f"{run}/metrics.jsonl")
        hours = ms[-1]["total_hours"]
        bounds.append((off, off + s[-1], V["phases"][k]))
        off += s[-1]
        if k == 0:                                   # single images: no context to compare
            continue
        st = np.array([m["step"] for m in ms]) + off - s[-1]
        a2.plot(st, [np.mean(m["psnr_by_context"]) for m in ms], color=V5, lw=2, marker="o", ms=4,
                label=V["sampled"] if k == 1 else None)
        a2.plot(st, [np.mean(m["psnr_t1_by_context"]) for m in ms], color=VAR, lw=2, marker="o", ms=4,
                label=V["oneshot"] if k == 1 else None)
    for ax in (a1, a2):
        for j, (a, b, name) in enumerate(bounds):
            if j % 2 == 1:
                ax.axvspan(a, b, color="#f1f0ec", zorder=0, lw=0)
            ax.text((a + b) / 2, 1.0, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    color=INK2, fontsize=8)
        ax.set_xlim(0, off)
        ax.set_xlabel(V["step"])
    a1.set_yscale("log")
    a1.set_ylabel(V["loss_y"])
    a1.set_title(V["loss_title"], pad=18)
    a2.set_ylabel(V["prev_y"])
    a2.set_title(V["prev_title"], pad=18)
    a2.legend(loc="center right", fontsize=9)
    a2.text(0.99, 0.03, f"{hours:.1f} {V['hours']}", transform=a2.transAxes, va="bottom", ha="right", color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def v5_context(T, V, out):
    ms = v5_metrics("runs/v5/metrics.jsonl")[-3:]                  # last three previews of phase 3
    p = np.mean([m["psnr_by_context"] for m in ms], 0)
    q = np.mean([m["psnr_t1_by_context"] for m in ms], 0)
    n = np.arange(len(p))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(n, p, color=V5, lw=2, marker="o", ms=4)
    ax.plot(n, q, color=VAR, lw=2, marker="o", ms=4)
    ax.text(n[-1] + 0.4, p[-1], V["sampled"], color=INK, va="center", fontsize=9)
    ax.text(n[-1] + 0.4, q[-1], V["oneshot"], color=INK, va="center", fontsize=9)
    ax.set_xlim(-0.5, n[-1] + 9)
    ax.set(title=V["ctx_title"], xlabel=V["ctx_x"], ylabel="PSNR (dB)")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def v5_latency(T, V, out, path="outputs/evals/timing.json"):
    if not os.path.exists(path):
        return
    r = json.load(open(path))
    W = sorted(int(k) for k in r["per_view_ms"])
    kv = [r["per_view_ms"][str(w)]["kv_cache"] for w in W]
    no = [r["per_view_ms"][str(w)]["no_cache"] for w in W]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(W, kv, color=V5, lw=2, marker="o", ms=5)
    ax.plot(W, no, color=VAR, lw=2, marker="o", ms=5)
    ax.text(W[-1] * 1.08, kv[-1], f"{V['kv']}  {kv[-1] / 1000:.1f} s", va="center", fontsize=9)
    ax.text(W[-1] * 1.08, no[-1], f"{V['no_kv']}  {no[-1] / 1000:.1f} s", va="center", fontsize=9)
    if "v4_ms_per_view" in r:
        ax.axhline(r["v4_ms_per_view"], color=V4, lw=1.5, ls=(0, (4, 3)))
        ax.text(W[0], r["v4_ms_per_view"] * 1.12, V["v4"], color=INK2, fontsize=9)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(W, [str(w) for w in W])
    ax.set_xlim(0.8, W[-1] * 6)
    ax.set(title=V["kv_title"], xlabel=V["kv_x"], ylabel=V["kv_y"])
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def v5_ablation(T, V, root, out):
    def means(run, n=1):
        cs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(root, f"{run}_s*_in{n}", "psnr.json")))]
        if not cs:
            return None
        return [np.mean([r["psnr"] for c in cs for r in c if r["phase"] == ph]) for ph in ("spin", "walk", "return")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw=dict(width_ratios=[1.6, 1]))
    runs = [(r, c) for r, c in (("v5", V5), ("v5window", VAR), ("v5noanchor", VAR2)) if means(r)]
    w = 0.8 / max(1, len(runs))
    for j, (run, col) in enumerate(runs):
        m = means(run)
        x = np.arange(3) + (j - (len(runs) - 1) / 2) * w
        a1.bar(x, m, w, color=col, edgecolor=SURFACE, linewidth=2, label=V["abl"][run], zorder=2)
        for xi, v in zip(x, m):
            a1.text(xi, v + 0.12, f"{v:.1f}", ha="center", va="bottom", fontsize=8, color=INK)
    a1.set_xticks(np.arange(3), [T["phases"][p] for p in ("spin", "walk", "return")])
    a1.set_ylim(8, 16.5)
    a1.grid(axis="x", visible=False)
    a1.legend(loc="upper left", fontsize=8.5, ncol=3)
    a1.set(title=V["abl_title"], ylabel="PSNR (dB)")
    names = [r for r in ("v5p1", "v5p2", "v5") if means(r)]
    vals = [np.mean(means(r)) for r in names]
    a2.bar(np.arange(len(names)), vals, 0.6, color=V5, edgecolor=SURFACE, linewidth=2, zorder=2)
    for i, v in enumerate(vals):
        a2.text(i, v + 0.12, f"{v:.1f}", ha="center", va="bottom", fontsize=9, color=INK)
    a2.set_xticks(np.arange(len(names)), [V["ph_names"][r] for r in names])
    a2.set_ylim(8, 16.5)
    a2.grid(axis="x", visible=False)
    a2.set(title=V["ph_title"])
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals", default="outputs/evals")
    ap.add_argument("--lang", choices=["en", "zh"], default="en")
    ap.add_argument("--only", choices=["train", "all"], default="all")
    args = ap.parse_args()
    style(args.lang)
    T = TEXT[args.lang]
    sfx = "" if args.lang == "en" else "_zh"
    training_curves(T, f"assets/training_curves{sfx}.png")
    if args.only == "all":
        data = load_evals(args.evals)
        rollout_psnr(T, data, f"assets/rollout_psnr{sfx}.png")
        phase_bars(T, data, f"assets/phase_psnr{sfx}.png")
        V = V5TEXT[args.lang]
        v5_training(T, V, f"assets/v5_training{sfx}.png")
        v5_context(T, V, f"assets/v5_context{sfx}.png")
        v5_latency(T, V, f"assets/v5_latency{sfx}.png")
        v5_ablation(T, V, args.evals, f"assets/v5_ablation{sfx}.png")
    print("done")


if __name__ == "__main__":
    main()
