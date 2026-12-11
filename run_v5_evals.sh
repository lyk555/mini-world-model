#!/bin/bash
# Benchmark the finished v5 model (runs/v5/ema.pt) on the 6 held-out rooms, then the
# ablations, the latency benchmark and the raw material for the video. Resumable: finished
# evals (psnr.json present) are skipped.
cd "$(dirname "$0")"
PY=.venv/Scripts/python
CK=${CK:-runs/v5/ema.pt}
ev() {   # name seed inputs extra-args...
  local name=$1 s=$2 n=$3; shift 3
  local out=outputs/evals/${name}_s${s}_in${n}
  [ -f "$out/psnr.json" ] && return 0
  echo "== $out $(date +%T)"
  $PY rollout.py --ckpt "$CK" --seed "$s" --inputs "$n" --out "$out" "$@" > /dev/null 2>> outputs/evals/v5_evals.err || echo "FAILED $out"
}
for n in 1 3; do for s in 1 2 3 4 5 6; do ev v5 $s $n; done; done                         # main result
for n in 1 3; do for s in 1 2 3 4 5 6; do ev v5window $s $n --order window; done; done    # ablation: order
for s in 1 2 3 4 5 6; do ev v5noanchor $s 1 --no-anchors; done                           # ablation: anchors
for p in p1 p2; do for s in 1 2 3 4 5 6; do CK=runs/v5_$p/ema.pt ev v5$p $s 1; done; done  # earlier phases
$PY outputs/v5_data/summary.py
$PY bench.py
$PY outputs/v5_data/dump.py --ckpt runs/v5/ema.pt
touch outputs/evals/v5_evals.done
