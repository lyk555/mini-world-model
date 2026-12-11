#!/bin/bash
# Everything after the four training phases, in order (resumable: finished steps are skipped):
# evaluations + summary/bench/dump, Atlas-3D post-training and its evaluation, distillation and its
# evaluation, orbit renders of the Gaussians for the video.
cd "$(dirname "$0")"
PY=.venv/Scripts/python
while [ ! -f runs/v5/done ]; do sleep 60; done
bash run_v5_evals.sh
ev() { local ck=$1 name=$2 s=$3 n=$4; shift 4; local out=outputs/evals/${name}_s${s}_in${n}
  [ -f "$out/psnr.json" ] && return 0; echo "== $out $(date +%T)"
  $PY rollout.py --ckpt "$ck" --seed "$s" --inputs "$n" --out "$out" "$@" > "$out.log" 2>> outputs/evals/v5_post.err || echo "FAILED $out"; }
mkdir -p runs/v5_3d runs/v5_distill
if [ ! -f runs/v5_3d/done ]; then
  echo "== train3d $(date +%T)"
  MWM_CKPT=1 $PY train3d.py --init runs/v5/latest.pt --out runs/v5_3d >> runs/v5_3d/train.log 2>> runs/v5_3d/train.err && touch runs/v5_3d/done
fi
if [ -f runs/v5_3d/ema.pt ]; then
  for s in 1 2 3 4 5 6; do ev runs/v5_3d/ema.pt v5_3d $s 1; done
  [ -f outputs/video_v5/assets/splat/000.png ] || $PY outputs/v5_data/splat_orbit.py outputs/evals/v5_3d_s1_in1 outputs/video_v5/assets/splat
fi
if [ ! -f runs/v5_distill/done ]; then
  echo "== distill $(date +%T)"
  MWM_CKPT=1 $PY distill5.py --init runs/v5/latest.pt --out runs/v5_distill >> runs/v5_distill/train.log 2>> runs/v5_distill/train.err && touch runs/v5_distill/done
fi
if [ -f runs/v5_distill/ema.pt ]; then
  for n in 1 3; do for s in 1 2 3 4 5 6; do ev runs/v5_distill/ema.pt v5distill $s $n; done; done
fi
$PY outputs/v5_data/summary.py
touch outputs/evals/v5_post.done
echo "== all done $(date +%T)"
