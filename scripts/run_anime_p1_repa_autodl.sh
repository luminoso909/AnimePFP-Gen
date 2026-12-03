#!/usr/bin/env bash
# Wait for the shared frozen teacher before starting the selected exact fork.
set -euo pipefail
cd /root/autodl-tmp/minigen
root="$PWD"
arm=${1:?Specify b1_50m_p1 or b2_50m_p1}
case "$arm" in
    b1_50m_p1|b2_50m_p1) ;;
    *) printf 'Unknown REPA arm %s\n' "$arm" >&2; exit 2 ;;
esac
export PYTHONPATH="$root/artifacts/exports/anime-faces-b1/p1_repa_code/src:$root/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
teacher=artifacts/cache/anime_faces_256/p1_repa_clip_v1
teacher_pid=${2:-}

image_python() {
    /root/miniconda3/bin/python -u -c '
import runpy
import site
import sys

site.addsitedir(".venv-cpu/lib/python3.12/site-packages")
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
' "$@"
}

while [[ ! -s "$teacher/index.json" || ! -s "$teacher/train.npy" ]]; do
    if [[ -z "$teacher_pid" ]] || ! kill -0 "$teacher_pid" 2>/dev/null || \
       [[ $(ps -p "$teacher_pid" -o stat=) == Z* ]]; then
        printf '%s\n' 'Teacher cache is unavailable; check its own receipt.' >&2
        exit 1
    fi
    sleep 5
done

nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv
image_python scripts/train_anime_p1_repa.py check --arm "$arm" --root "$root"
image_python scripts/train_anime_p1_repa.py train --arm "$arm" --root "$root"
image_python scripts/train_anime_p1_repa.py accept --arm "$arm" --root "$root"
