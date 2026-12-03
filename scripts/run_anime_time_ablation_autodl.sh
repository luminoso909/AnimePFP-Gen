#!/usr/bin/env bash
# AutoDL 无卡检查和切卡后的双组训练、评价入口。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/artifacts/exports/anime-faces-b1/time_ablation_code/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
test -f "$PYTHONPATH/minigen/training/time_sampling.py"

image_python() {
    /root/miniconda3/bin/python -u -c '
import runpy
import site
import sys

site.addsitedir(".venv-cpu/lib/python3.12/site-packages")
sys.path.insert(0, "scripts")
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
' "$@"
}

case "${1:-}" in
    check)
        exec .venv-cpu/bin/python -u scripts/train_anime_time_ablation.py check
        ;;
    run)
        nvidia-smi --query-gpu=name,memory.free,memory.total,utilization.gpu --format=csv
        df -h .
        runs=artifacts/runs/anime_faces_256/b1_time_ablation_v1
        mkdir -p "$runs"
        exec 9>"$runs/workflow.lock"
        flock -n 9
        workers=()
        for arm in uniform mid60; do
            nohup bash scripts/run_anime_time_ablation_autodl.sh train-arm "$arm" \
                </dev/null > "$runs/$arm.log" 2>&1 9>&- &
            workers+=("$!")
        done
        failed=0
        for worker in "${workers[@]}"; do
            wait "$worker" || failed=1
        done
        test "$failed" -eq 0
        image_python scripts/evaluate_anime_time_ablation.py
        ;;
    train-arm)
        arm=${2:?Specify uniform or mid60}
        case "$arm" in uniform|mid60) ;; *) exit 2 ;; esac
        directory="artifacts/runs/anime_faces_256/b1_time_ablation_v1/$arm"
        if [[ -s "$directory/result.json" ]] && python3 -c '
import json
import sys
from pathlib import Path
p = Path(sys.argv[1])
result = json.loads((p / "result.json").read_text())
run = json.loads((p / "run.json").read_text())
assert result["status"] == "completed" and result["step"] == 3000
assert result["attempt_id"] == run["attempt_id"]
' "$directory"; then
            printf '%s already completed at 3000 steps\n' "$arm"
            exit 0
        fi
        resume=()
        if [[ -s "$directory/last.pt" ]]; then
            resume=(--resume "$directory/last.pt")
        fi
        image_python scripts/train_anime_time_ablation.py train --arm "$arm" "${resume[@]}"
        ;;
    evaluate)
        shift
        image_python scripts/evaluate_anime_time_ablation.py "$@"
        ;;
    *)
        printf 'Usage: %s {check|run|evaluate}\n' "$0" >&2
        exit 2
        ;;
esac
