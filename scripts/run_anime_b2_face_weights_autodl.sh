#!/usr/bin/env bash
# 使用 AutoDL 已有数据和依赖执行五官加权 Flow 的两组对照。
set -euo pipefail
bundle="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
root="${MINIGEN_FACE_WEIGHTS_ROOT:-/root/autodl-tmp/minigen}"
cd "$root"
export PYTHONPATH="$bundle/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
runs=artifacts/runs/anime_faces_256/b2_face_weights_v1
mkdir -p "$runs"

image_python() {
    /root/miniconda3/bin/python -u -c '
import runpy
import site
import sys
from pathlib import Path

site.addsitedir(".venv-cpu/lib/python3.12/site-packages")
sys.argv = sys.argv[1:]
sys.path.insert(0, str(Path(sys.argv[0]).parent))
runpy.run_path(sys.argv[0], run_name="__main__")
' "$bundle/scripts/$1" "${@:2}" --root "$root"
}

case "${1:-}" in
    train)
        arm=${2:?Specify control or weighted}
        case "$arm" in control|weighted) ;; *) exit 2 ;; esac
        nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv
        df -h .
        resume=()
        if [[ -s "$runs/$arm/last.pt" ]]; then
            resume=(--resume "$runs/$arm/last.pt")
        fi
        image_python train_anime_b2_face_weights.py train --arm "$arm" "${resume[@]}"
        ;;
    evaluate)
        exec 9>"$runs/evaluate.lock"
        flock -n 9
        image_python render_anime_roi_blind.py generate
        image_python render_anime_roi_blind.py render
        ;;
    *)
        script=${1:?Supply a Python script in the bundle}
        image_python "$script" "${@:2}"
        ;;
esac
