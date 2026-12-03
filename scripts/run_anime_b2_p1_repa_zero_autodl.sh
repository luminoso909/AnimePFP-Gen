#!/usr/bin/env bash
set -Eeuo pipefail

root=${MINIGEN_AUTODL_ROOT:-/root/autodl-tmp/minigen}
code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
train_script=train_anime_b2_p1_repa_zero.py
cache_script=cache_anime_repa_dinov2.py
eval_script=evaluate_anime_b2_p1_repa_zero.py
original_src=$root/artifacts/exports/anime-faces-b1/six_30k_code/src
output=$root/artifacts/exports/anime-faces-b1/b2_p1_repa_zero
weights=$root/artifacts/runs/anime_faces_256/b2_50m_p1_repa_zero_dinov2_l12
teacher=$root/artifacts/cache/anime_faces_256/b2_p1_repa_dinov2_l12
mode=${1:-status}

cd "$root"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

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
' "$code/scripts/$1" "${@:2}"
}

training_python() {
    PYTHONPATH="$code/src:$code/scripts" image_python "$@"
}

evaluation_python() {
    PYTHONPATH="$original_src:$code/scripts" image_python "$eval_script" "$@" --root "$root"
}

record_phase() {
    printf '%s\t%s\n' "$(date -u +%FT%TZ)" "$1" > "$output/.phase.pending"
    mv "$output/.phase.pending" "$output/phase.tsv"
}

stage() {
    phase=$1
    shift
    record_phase "$phase"
    "$@"
}

lock_workflow() {
    mkdir -p "$output"
    exec 9> "$output/.workflow.lock"
    flock -n 9
    phase=initializing
    trap 'code=$?; record_phase "failed/$phase/$code"; exit "$code"' ERR
}

training_completed() {
    [[ -s "$weights/result.json" ]] && /root/miniconda3/bin/python -c '
import json
import sys
from pathlib import Path

result = json.loads(Path(sys.argv[1]).read_text())
raise SystemExit(not (result.get("status") == "completed" and result.get("step") == 30000))
' "$weights/result.json"
}

prepare_teacher() {
    if [[ ! -s "$teacher/index.json" ]]; then
        stage assets training_python "$cache_script" assets --root "$root" --base-url "${MINIGEN_ASSET_BASE_URL:-https://huggingface.co}"
        stage cache training_python "$cache_script" build --root "$root" --device cuda --batch-size 16
    fi
}

case "$mode" in
    status)
        nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv
        df -h "$root"
        if [[ -f "$output/phase.tsv" ]]; then cat "$output/phase.tsv"; fi
        if [[ -f "$weights/metrics.jsonl" ]]; then tail -n 1 "$weights/metrics.jsonl"; fi
        ;;
    ready)
        training_python "$cache_script" --help
        training_python "$train_script" --help
        evaluation_python --help
        ;;
    cache)
        lock_workflow
        stage gpu nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv
        prepare_teacher
        record_phase teacher_ready
        ;;
    run)
        lock_workflow
        stage gpu nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv
        if ! training_completed; then
            prepare_teacher
            export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
            stage preflight training_python "$train_script" check --root "$root"
            resume=()
            if [[ -s "$weights/last.pt" ]]; then resume=(--resume "$weights/last.pt"); fi
            stage training training_python "$train_script" train --root "$root" "${resume[@]}"
        fi
        export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
        stage acceptance training_python "$train_script" accept --root "$root"
        stage milestone_samples evaluation_python milestones
        stage benchmark_generation evaluation_python generate
        stage blind_render evaluation_python render
        record_phase awaiting_blind_scores
        ;;
    score)
        scores=${2:?Provide the frozen anonymous score input}
        lock_workflow
        export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
        stage score_lock evaluation_python freeze --scores "$scores"
        stage deblind evaluation_python reveal
        stage report evaluation_python report
        stage evaluation_verification evaluation_python verify-final
        record_phase evaluation_reported
        ;;
    *)
        printf 'Usage: %s [status | ready | cache | run | score SCORE_FILE]\n' "$0" >&2
        exit 2
        ;;
esac
