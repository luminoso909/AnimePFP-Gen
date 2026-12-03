#!/usr/bin/env bash
# 复用已验收的 AutoDL 镜像、依赖和源码快照执行头像盲评预检与采样。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/artifacts/exports/anime-faces-b1/time_ablation_code/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

image_python() {
    /root/miniconda3/bin/python -u -c '
import runpy
import site
import sys

site.addsitedir(".venv-cpu/lib/python3.12/site-packages")
sys.path.insert(0, "scripts")
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
' scripts/generate_anime_scale_benchmark.py "$@"
}

case "${1:-}" in
    preflight)
        shift
        image_python preflight "$@"
        ;;
    generate)
        shift
        nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv
        export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
        if (( $# > 0 )); then
            image_python generate "$@"
        else
            image_python generate --arm b1_50m_20k
            image_python generate --arm b2_50m_20k
        fi
        ;;
    *)
        printf '%s\n' 'Usage: run_anime_scale_benchmark_autodl.sh {preflight|generate} [options]' >&2
        exit 2
        ;;
esac
