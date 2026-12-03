#!/usr/bin/env bash
# Run the approved B1 patch1 Mid60 branch on the frozen six-model package.
set -euo pipefail
cd /root/autodl-tmp/minigen
root="$PWD"
export PYTHONPATH="$root/artifacts/exports/anime-faces-b1/six_30k_code/src:$root/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0

image_python() {
    /root/miniconda3/bin/python -u -c '
import runpy
import site
import sys

site.addsitedir(".venv-cpu/lib/python3.12/site-packages")
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
' scripts/train_anime_b1_p1_mid60.py "$1" --root "$root"
}

case "${1:-}" in
    workflow)
        nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv
        image_python check
        image_python train
        image_python accept
        ;;
    check|train|accept)
        image_python "$1"
        ;;
    *)
        printf '%s\n' 'Usage: run_anime_b1_p1_mid60_autodl.sh {workflow|check|train|accept}' >&2
        exit 2
        ;;
esac
