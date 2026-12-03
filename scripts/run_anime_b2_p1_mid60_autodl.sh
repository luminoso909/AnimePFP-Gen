#!/usr/bin/env bash
# Run the approved 5k training branch, then produce the paired benchmark.
set -euo pipefail
cd /root/autodl-tmp/minigen
root="$PWD"
export PYTHONPATH="$root/artifacts/exports/anime-faces-b1/six_30k_code/src:$root/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
output=artifacts/exports/anime-faces-b1/b2_p1_mid60_benchmark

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

generate_benchmark() {
    image_python scripts/evaluate_anime_b2_p1_mid60.py generate
    image_python scripts/evaluate_anime_b2_p1_mid60.py render
    .venv-cpu/bin/python - "$output" <<'PY'
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

output = Path(sys.argv[1])
manifest = output / "review/export_manifest.json"
digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
ready = {"status": "awaiting_export", "manifest_sha256": digest,
         "time_utc": datetime.now(UTC).isoformat()}
pending = output / "workflow.tmp"
pending.write_text(json.dumps(ready, indent=2) + "\n")
pending.replace(output / "workflow.json")
PY
}

case "${1:-}" in
    check)
        nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv
        image_python scripts/train_anime_b2_p1_mid60.py check --root "$root"
        ;;
    train)
        nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv
        image_python scripts/train_anime_b2_p1_mid60.py check --root "$root"
        image_python scripts/train_anime_b2_p1_mid60.py train --root "$root"
        image_python scripts/train_anime_b2_p1_mid60.py accept --root "$root"
        ;;
    workflow)
        bash "$0" train
        generate_benchmark
        ;;
    after-train)
        train_pid=${2:?Specify the existing training wrapper PID}
        run=artifacts/runs/anime_faces_256/b2_50m_p1_mid60_25k_30k
        while [[ ! -s "$run/acceptance.json" ]]; do
            if ! kill -0 "$train_pid" 2>/dev/null || [[ $(ps -p "$train_pid" -o stat=) == Z* ]]; then
                printf '%s\n' 'Training exited before acceptance. Check the training log.' >&2
                exit 1
            fi
            sleep 5
        done
        generate_benchmark
        ;;
    evaluate)
        generate_benchmark
        ;;
    *)
        printf '%s\n' 'Usage: run_anime_b2_p1_mid60_autodl.sh {check|train|evaluate|workflow|after-train PID}' >&2
        exit 2
        ;;
esac
