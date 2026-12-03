#!/usr/bin/env bash
# 从独立源码快照运行六组正式训练及最终采样。
set -euo pipefail
bundle="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
root="${MINIGEN_SIX_ROOT:-/root/autodl-tmp/minigen}"
cd "$root"
export PYTHONPATH="$bundle/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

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

action=${1:?Specify workflow, check, train-arm or sample-arm}
shift
case "$action" in
    workflow)
        exec .venv-cpu/bin/python -u "$bundle/scripts/watch_anime_six.py" --root "$root" --bundle "$bundle"
        ;;
    check)
        image_python train_anime_six.py check "$@"
        ;;
    train-arm)
        arm=${1:?Specify arm}
        directory="artifacts/runs/anime_faces_256/six_30k_v1/$arm"
        resume=()
        if [[ -s "$directory/last.pt" ]]; then
            resume=(--resume "$directory/last.pt")
        fi
        image_python train_anime_six.py train --arm "$arm" "${resume[@]}"
        ;;
    sample-arm)
        image_python evaluate_anime_six.py generate --arm "${1:?Specify arm}"
        ;;
    *)
        image_python evaluate_anime_six.py "$action" "$@"
        ;;
esac
