#!/usr/bin/env bash
# 在已运行的 AutoDL 上执行已通过视觉教师探针的消融工作流。
set -euo pipefail
bundle="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
root="${MINIGEN_REPA_ROOT:-/root/autodl-tmp/minigen}"
cd "$root"
export PYTHONPATH="$bundle/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
runs=artifacts/runs/anime_faces_256/b2_repa_v1
mkdir -p "$runs"

image_python() {
    /root/miniconda3/bin/python -u -c '
import runpy
import site
import sys

site.addsitedir(".venv-cpu/lib/python3.12/site-packages")
sys.argv = sys.argv[1:]
sys.path.insert(0, str(__import__("pathlib").Path(sys.argv[0]).parent))
runpy.run_path(sys.argv[0], run_name="__main__")
' "$bundle/scripts/$1" "${@:2}" --root "$root"
}

case "${1:-}" in
    cache)
        exec 9>"$runs/cache.lock"
        flock -n 9
        image_python cache_anime_repa_teacher.py check
        image_python cache_anime_repa_teacher.py cache --device cuda --batch-size 32
        ;;
    train)
        arm=${2:?Specify control or repa}
        case "$arm" in control|repa) ;; *) exit 2 ;; esac
        nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv
        df -h .
        resume=()
        if [[ -s "$runs/$arm/last.pt" ]]; then
            resume=(--resume "$runs/$arm/last.pt")
        fi
        image_python train_anime_b2_repa.py train --arm "$arm" "${resume[@]}"
        ;;
    evaluate)
        exec 9>"$runs/evaluate.lock"
        flock -n 9
        image_python render_anime_repa_blind.py generate
        image_python render_anime_repa_blind.py render
        ;;
    *)
        printf 'Usage: %s {cache|train control|train repa|evaluate}\n' "$0" >&2
        exit 2
        ;;
esac
