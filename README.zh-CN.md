# mini-world-model

[English](README.md) | **中文**

一个我从零搭起来、在笔记本上训练的小型空间世界模型，用来弄清楚 World Labs Atlas 这类模型是怎么工作的。
**v5** 照着公开的 [Atlas 技术报告](https://arxiv.org/abs/2612.12474) 从头重做：除了数据集，其余都按报告来。

**带位姿的视角排成一条长 token 序列 → 一个 Transformer（全局层 + 局部层，RoPE + RICE）→ FLUX.2 潜空间、x 预测 flow →
从 KV 缓存分层生成 → 尺度锚点 → Atlas-3D 深度与三维高斯 → 8 步蒸馏**

给它一张从没见过的房间照片，它沿着相机路线一帧帧画出新视角；画完的每一帧，都成为后面视角的上下文。

![v5 rollout](assets/v5_rollout.gif)

> [!NOTE]
> 这是我用来研究架构的个人项目，与 World Labs 无关。v5 是按我对 Atlas 报告的理解实现的，数据和规模是我自己的。
>
> 全部在一台笔记本上完成（RTX 4060，8GB 显存）：程序生成的房间，3940 万参数，四个训练阶段约 9 个 GPU 小时。
> 在这个规模下效果很有限——没见过的地方靠编，经常编错，纹理会漂，真实照片处理不了。
> **v5 更接近 Atlas，但在这个算力下分数比 v4 低**（见"结果"）。做这个是想把每个设计亲手实现一遍，再测出它到底起了多大作用。

## 快速开始

```bash
git clone https://github.com/lyk555/mini-world-model.git
cd mini-world-model
python -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.venv/Scripts/python -m pip install -r requirements.txt
```

（Linux / macOS 用 `.venv/bin/python`。）需要 8GB 显存的 NVIDIA 显卡。

v5 用冻结的 FLUX.2 自编码器：从 [black-forest-labs/FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)
（Apache-2.0）的 `vae` 文件夹下载 `config.json` 和 `diffusion_pytorch_model.safetensors`，放到 `runs/flux2_vae/`。
再从 [Releases](https://github.com/lyk555/mini-world-model/releases) 下载 v5 权重：`v5-3d.pt` → `runs/v5_3d/ema.pt`
（世界模型 + Atlas-3D 头），可选 `v5-distill.pt` → `runs/v5_distill/ema.pt`（8 步学生模型）。

```bash
.venv/Scripts/python rollout.py --ckpt runs/v5_3d/ema.pt --seed 7 --inputs 1   # 103 帧滚动生成，和真实画面对比
.venv/Scripts/python explore.py --ckpt runs/v5_3d/ema.pt                       # 用 WASD 走动
.venv/Scripts/python explore.py --ckpt runs/v5_distill/ema.pt                  # 更快（8 步），画面更平，没有深度
```

`rollout.py` 会输出 GIF（真实 | 生成）和每帧 PSNR；用 Atlas-3D 权重时还会输出深度图和三维高斯（`gaussians.npz`）。
`explore.py` 按键：**W/S** 前后 · **A/D** 转向 · **Q/E** 平移 · **R/F** 抬头低头 · **G** 真实画面 · **N** 换房间 ·
**P** 保存 `.ply` · **Esc** 退出。交互时一次只生成一个视角：`v5_3d` 每步约 2.5 秒（含给地图用的深度），蒸馏版约 0.3 秒，
但它没有深度头（地图就没有意义了）。

v4（128 像素 + 3D 缓存）照样能用：`explore.py --ckpt runs/latent128_cache/ema.pt`，见[早期版本](#早期版本v2v4)。

## v5 怎么工作

**数据**（`miniatlas/scene.py`、`miniatlas/data5.py`）——唯一没照搬 Atlas 的部分。随机房间在 GPU 上光线投射渲染，
RGB、深度、位姿都是精确的。相机在每个房间里走 96 帧；训练序列按 Atlas 的方法挑：用深度重投影算帧间共视度，
只在 0 < 共视度 ≤ 0.5 的帧之间连边，再在图上随机深度优先游走。

**潜空间**（`miniatlas/vae5.py`）。冻结的 FLUX.2 自编码器把 256×256 的图压成 16×16×128（先降 8 倍，再把 2×2 块折进通道，
用 VAE 自带的 batch-norm 统计量归一化）。一个潜像素就是一个 token，一个视角 256 个 token。

**一条序列、一个 Transformer**（`miniatlas/model5.py`）。单流 DiT，注意力和 MLP 并行，adaLN 调制，GQA、QK 归一化、零初始化；
12 层、宽 512。全局层看整条序列，局部层只看本视角，两种交替；只有全局层需要 KV 缓存。

**相机写进注意力**（`model5.py`）。每个 128 维的头分成 28/40/40 维给 RoPE（帧、行、列），再加 20 维 RICE：
查询和键都变到各自像素光线的局部坐标系里，注意力只取决于相机之间的相对位姿。整个场景一起平移旋转，
输出变化 1.1e-6（相对误差，fp32；`outputs/v5_data/checks.py`）。10% 的时间用空相机 S = diag(1,1,1,−1) 代替位姿，
采样时就能做相机引导（2.5）。

**训练**（`train5.py`、`miniatlas/flow5.py`）。教师强制：同一段序列放两遍，先干净后加噪；第 k 个加噪视角只看它前面
k−1 个干净视角和它自己，一次前向就练到所有上下文长度。x 预测、1/t² 加权、偏移 logit-normal 噪声水平，10% 取 t = 1。
四个阶段同报告：单图（3k 步）→ 16 视角（20k）→ 加尺度锚点（8k）→ 32 视角并线性降学习率（5k）。

**推理**（`miniatlas/world5.py`）。画完的视角只写进 KV 缓存一次，新视角直接读，过去的视角永不重算。缓存推理和训练时的
预测相差 7.1e-7。默认按分层顺序：大约每 8 帧一个关键帧，按二进制位反转顺序先画；然后关键帧之间的各段并行补全，
每段看所有关键帧和本段已画好的视角。

**尺度锚点**（`data5.py`、`model5.py`）。一张照片分不清是近处的小房间还是远处的大房间。输入照片里最多 16 个像素变成额外的
token，带着光线和深度的对数；训练时场景随机缩放 2^U(−3,3)，模型只能从锚点读出尺度。

**Atlas-3D**（`miniatlas/atlas3d.py`、`train3d.py`）。后训练在画面 token 后面加深度 token；几个头读出对数深度、置信度和每像素的
高斯参数，再用一个很小的可微高斯渲染器（`miniatlas/splat.py`，自己写的，不是 gsplat）渲染成图。训练时对自己的深度做计划采样，
并在留出视角上加渲染损失。

**蒸馏**（`distill5.py`）。DMD + 学生自己的滚动生成：学生用 8 步采样器、基于自己画过的历史生成整段序列；冻结的老师（带引导）
和一个评论家告诉它哪里不像。没有对抗头。

## 结果

测试和以前一样：给 1 或 3 张没见过的房间照片，沿固定路线生成 103 帧——原地转一圈、往前走 40 步、原路走回来——每帧和真实渲染对比。
6 个房间；所有版本都在 128×128 下算 PSNR。

<p align="center"><img src="assets/phase_psnr_zh.png" width="900"></p>

v5 比 v4 低 2–4 dB。我的理解是：v4 有一个显式的 3D 缓存，把见过的东西直接投影过去，是很强的几何捷径；v5 和 Atlas 一样，
只靠注意力记忆，在 3900 万参数和合成数据下还记不准。v5 的颜色也偏艳（平均饱和度 0.45–0.52，真实为 0.40），
可能是相机引导 2.5 太强。

<p align="center"><img src="assets/v5_ablation_zh.png" width="900"><br>
<sub>左：Atlas 的设计确实有用。分层顺序生成比滑动窗口（24 个视角、按顺序）在走回来阶段高 2.5 dB；尺度锚点主要帮"往前走"。
右：每个训练阶段结束时的 v5。</sub></p>

<p align="center"><img src="assets/v5_context_zh.png" width="900"><br>
<sub>上下文越多画得越准：已知前面真实视角时，第 k 个视角的 PSNR（训练末期预览）。</sub></p>

<p align="center"><img src="assets/v5_latency_zh.png" width="900"><br>
<sub>每个视角的生成时间（50 步 × 2 次引导）。用 KV 缓存一直是 2.3 秒左右；每次重算 31 个上下文视角要 70 秒（29.9 倍）。</sub></p>

**Atlas-3D**（6 个房间，1 张照片）：从生成画面估出的深度，和真实房间比 AbsRel 为 0.39（δ<1.25 占 45%）；每 4 帧取一帧建高斯，在留出的视角上是 12.2 dB（和生成画面本身比是 14.4 dB）。其中很大一部分是生成画面本身的错：同一个头换成真实画面，AbsRel 为 0.29（δ<1.25 占 53%），高斯 17.5 dB——这个 3D 头还很粗糙。（3D 后训练的预览 AbsRel 约 0.05，是把真实深度当上下文测的，偏乐观。）

**蒸馏**：每个视角 0.82 秒 → 0.11 秒。PSNR 反而*上升*（1 张照片 13.0 → 14.2 dB，3 张 14.3 → 16.1 dB），但学生的画面
更平、更灰（饱和度 0.34–0.36）。PSNR 偏爱这种平均出来的颜色，所以这不代表画质更好。

<p align="center"><img src="assets/v5_training_zh.png" width="900"><br>
<sub>四个阶段的训练损失，以及固定验证序列上的预览 PSNR；共 8.6 小时。</sub></p>

全部数字：`outputs/v5_data/summary.json`、`outputs/evals/*/psnr.json`、`outputs/evals/timing.json`。
只给一张照片时房间大部分没见过，PSNR 也会把合理的想象算成错误。

## 从头训练

时间都是在 RTX 4060 笔记本（8GB）上。

```bash
bash run_v5_phases.sh    # 四个阶段 -> runs/v5_p0、v5_p1、v5_p2、v5（约 9 小时），可断点续跑
bash run_v5_post.sh      # 评测、Atlas-3D（约 1 小时）、蒸馏（约 2.5 小时）以及它们的评测
```

8GB 很紧。脚本把显存分配上限设在 87%（`MWM_MEM_FRAC`）：超过物理显存后，Windows 会悄悄借用共享内存，训练慢 10 倍左右。
第二阶段用梯度累积（`MWM_ACCUM=2`），第三阶段和后训练用激活检查点（`MWM_CKPT=1`），滚动生成时一次最多并行 4 段（`MWM_PAR`）。

## 和 Atlas 的差别

| | mini-world-model v5 | Atlas |
|---|---|---|
| 数据 | 程序生成的房间，深度和位姿精确 | 海量真实视频、扫描、位姿 |
| 规模 | 3940 万参数，256×256，约 9 GPU 小时 | 数十亿参数，最高 1440p |
| 自编码器 | FLUX.2（冻结） | FLUX.2 |
| 架构、RoPE + RICE、教师强制、分阶段训练 | 照报告实现，缩小尺寸 | — |
| 高斯渲染器 | 自己写的最小实现 | — |
| 损失 | 只有 flow 损失，没有感知损失 | — |
| 蒸馏 | DMD，没有对抗头 | DMD + 对抗 |

## 局限

- 只在合成房间上训练，真实照片不行。
- 没见过的地方靠编，经常编错，错误会沿着序列传下去；1 张照片的 PSNR 约 13 dB。
- 深度和高斯继承了生成画面的错误（见 Atlas-3D 的数字）。
- 蒸馏后的学生很快，但画面明显更平。
- 只有 6 个评测房间，图表只看趋势。

## 早期版本（v2–v4）

v2–v4 是 Atlas 报告公开之前我自己的设计：小自编码器得到 128×128 的 RGB-D 潜变量，Plücker 射线图作为输入通道，
最多 4 个检索出来的上下文视角的多视角 DiT，以及（v4）把点云 3D 缓存投影到目标视角。代码（`miniatlas/model.py`、`world.py`、
`cache.py`、`train.py`）和 v4 的演示都还在仓库里。

![v4 demo](assets/demo.gif)

<p align="center"><img src="assets/rollout_psnr_zh.png" width="900"></p>

```bash
.venv/Scripts/python train_ae.py --out runs/ae128 --res 128 --steps 8000
.venv/Scripts/python train.py --out runs/latent128 --ae runs/ae128/ae.pt --steps 30000
.venv/Scripts/python train.py --out runs/latent128_cache --ae runs/ae128/ae.pt \
    --init runs/latent128/latest.pt --cache_extra 4 --bs 16 --steps 15000 --lr 1e-4 --warmup 200
```

## 参考

- World Labs，*Atlas* 技术报告 —— [arXiv:2612.12474](https://arxiv.org/abs/2612.12474)（本项目不是官方实现）
- Black Forest Labs，*FLUX.2* —— [自编码器权重](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)
- Peebles & Xie，*DiT* —— [arXiv:2212.09748](https://arxiv.org/abs/2212.09748)
- Liu et al.，*Rectified Flow* —— [arXiv:2209.03003](https://arxiv.org/abs/2209.03003)
- Esser et al.，*SD3* —— [arXiv:2403.03206](https://arxiv.org/abs/2403.03206)
- Kerbl et al.，*3D Gaussian Splatting* —— [arXiv:2308.04079](https://arxiv.org/abs/2308.04079)
- Yin et al.，*DMD* —— [arXiv:2311.18828](https://arxiv.org/abs/2311.18828)；*DMD2* —— [arXiv:2405.14867](https://arxiv.org/abs/2405.14867)
- Chen et al.，*Diffusion Forcing* —— [arXiv:2407.01392](https://arxiv.org/abs/2407.01392)
- Ren et al.，*GEN3C* —— [arXiv:2503.03751](https://arxiv.org/abs/2503.03751)（v4 的 3D 缓存）

## 许可

[MIT](LICENSE)。FLUX.2 自编码器权重为 Apache-2.0，本仓库不重新分发。
