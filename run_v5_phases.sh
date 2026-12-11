#!/bin/bash
# Train v5 through the four Atlas phases (see train5.py). Resumable: rerun to continue.
set -e
cd "$(dirname "$0")"
PY=.venv/Scripts/python
run() {   # phase out init
  mkdir -p "$2"
  [ -f "$2/done" ] && return 0
  $PY train5.py --phase "$1" --out "$2" ${3:+--init "$3"} >> "$2/train.log" 2>> "$2/train.err"
  touch "$2/done"
}
run 0 runs/v5_p0
run 1 runs/v5_p1 runs/v5_p0/latest.pt
MWM_ACCUM=2 run 2 runs/v5_p2 runs/v5_p1/latest.pt
MWM_CKPT=1 run 3 runs/v5    runs/v5_p2/latest.pt
