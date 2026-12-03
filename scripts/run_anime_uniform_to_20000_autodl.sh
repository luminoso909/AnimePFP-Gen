#!/usr/bin/env bash
# 使用原消融源码快照恢复 Uniform 到一个显式指定的分支更新编号。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/artifacts/exports/anime-faces-b1/time_ablation_code/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
test -f "$PYTHONPATH/minigen/training/time_sampling.py"

directory=artifacts/runs/anime_faces_256/b1_time_ablation_v1/uniform_to_20000
mkdir -p "$directory"
exec 9>"$directory/.continuation.lock"
flock -n 9
exec /root/miniconda3/bin/python -u -c '
import runpy
import site
import sys

site.addsitedir(".venv-cpu/lib/python3.12/site-packages")
sys.path.insert(0, "scripts")
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
' scripts/train_anime_uniform_to_20000.py "$@"
