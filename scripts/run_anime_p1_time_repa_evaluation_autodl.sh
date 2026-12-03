#!/usr/bin/env bash
# Wait for accepted checkpoints, then sample and render on the existing AutoDL instance.
set -euo pipefail
cd /root/autodl-tmp/minigen
root="$PWD"
export PYTHONPATH="$root/artifacts/exports/anime-faces-b1/six_30k_code/src:$root/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
runner=scripts/evaluate_anime_p1_time_repa.py
runs=(b1_50m_p1_mid60_25k_30k b1_50m_p1_repa_25k_30k b2_50m_p1_repa_25k_30k)
arms=(b1_p1_mid60 b1_p1_repa b2_p1_repa)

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

if [[ $# == 3 ]]; then
    pids=("$@")
    for index in "${!runs[@]}"; do
        acceptance="artifacts/runs/anime_faces_256/${runs[$index]}/acceptance.json"
        pid="${pids[$index]}"
        while [[ ! -s "$acceptance" ]]; do
            status=$(ps -p "$pid" -o stat=) || status=''
            if [[ -z "$status" || "$status" == Z* ]]; then
                printf 'Run %s exited before acceptance.\n' "${runs[$index]}" >&2
                exit 1
            fi
            sleep 15
        done
    done
elif [[ $# != 0 ]]; then
    printf 'Pass either zero arguments or the Mid60, B1 REPA, and B2 REPA wrapper PIDs.\n' >&2
    exit 2
fi

image_python "$runner" baselines
for arm in "${arms[@]}"; do
    image_python "$runner" generate --arm "$arm"
done
image_python "$runner" render
