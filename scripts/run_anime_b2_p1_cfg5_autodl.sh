#!/usr/bin/env bash
# 使用已经验收的冻结推理环境，只生成三个 B2 patch1 30k EMA 的 CFG 5 对照。
set -euo pipefail
root="${MINIGEN_CFG5_ROOT:-/root/autodl-tmp/minigen}"
cd "$root"
export PYTHONPATH="$root/artifacts/exports/anime-faces-b1/six_30k_code/src:$root/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0

nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv
/root/miniconda3/bin/python -u -c '
import runpy
import site
import sys

site.addsitedir(".venv-cpu/lib/python3.12/site-packages")
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
' scripts/generate_anime_b2_p1_cfg5.py --root "$root"
