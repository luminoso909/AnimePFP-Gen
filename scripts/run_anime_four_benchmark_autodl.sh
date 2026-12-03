#!/usr/bin/env bash
# 仅采样四组 50M 30k EMA；回传确认后关闭 AutoDL，不执行训练。
set -euo pipefail
root="${MINIGEN_FOUR_ROOT:-/root/autodl-tmp/minigen}"
cd "$root"
export PYTHONPATH="$root/artifacts/exports/anime-faces-b1/six_30k_code/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
output="artifacts/exports/anime-faces-b1/four_50m_30k_benchmark"
scope="configs/benchmark/anime_faces_v1_four_50m_30k.json"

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
' "$root/scripts/$1" "${@:2}" --root "$root"
}

workflow_state() {
    .venv-cpu/bin/python - "$output" "$scope" "$@" <<'PY'
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

output, scope = Path(sys.argv[1]), Path(sys.argv[2])
status, code = sys.argv[3], int(sys.argv[4])
output.mkdir(parents=True, exist_ok=True)
state = {
    "schema": "minigen.anime_four.workflow.v1",
    "status": status,
    "scope_sha256": hashlib.sha256(scope.read_bytes()).hexdigest(),
    "time_utc": datetime.now(UTC).isoformat(),
    "exit_code": code,
    "training_updates": 0,
}
deck = output / "review/deck.json"
if deck.exists():
    state["deck_sha256"] = hashlib.sha256(deck.read_bytes()).hexdigest()
pending = output / "workflow.pending"
pending.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n")
pending.replace(output / "workflow.json")
PY
}

generate_all() {
    nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv
    for arm in b1_50m_p2 b2_50m_p2 b1_50m_p1 b2_50m_p1; do
        if [[ -s "$output/generation/$arm/receipt.json" ]]; then
            image_python generate_anime_four_benchmark.py verify --arm "$arm" \
                --output "$output/generation"
        else
            image_python generate_anime_four_benchmark.py generate --arm "$arm" \
                --output "$output/generation"
        fi
    done
}

shutdown_after_export() {
    .venv-cpu/bin/python - "$output" <<'PY'
import hashlib
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

output = Path(sys.argv[1])
state = json.loads((output / "workflow.json").read_text())
deadline = time.monotonic() + 300
exported = False
while time.monotonic() < deadline:
    marker = output / "local_export_verified.json"
    if marker.exists():
        confirmation = json.loads(marker.read_text())
        exported = (
            confirmation.get("scope_sha256") == state["scope_sha256"]
            and confirmation.get("deck_sha256") == state["deck_sha256"]
            and confirmation.get("all_png_hashes_verified") is True
            and confirmation.get("generation_png_count") == 1024
            and confirmation.get("anonymous_card_count") == 208
        )
    if exported:
        break
    time.sleep(5)
receipt = {
    "requested_at_utc": datetime.now(UTC).isoformat(),
    "reason": "four-model GPU sampling and anonymous render completed",
    "scope_sha256": state["scope_sha256"],
    "deck_sha256": state["deck_sha256"],
    "export_verified_locally": exported,
    "remote_results_retained": True,
    "export_grace_seconds": 300,
    "command": "/usr/bin/shutdown",
}
(output / "shutdown_requested.json").write_text(
    json.dumps(receipt, ensure_ascii=False, indent=2) + "\n"
)
print("GPU work complete; requesting AutoDL shutdown", flush=True)
subprocess.run(["/bin/bash", "/usr/bin/shutdown"], check=True)
PY
}

stop_failed_run() {
    code=$?
    trap - ERR
    workflow_state failed "$code" || true
    .venv-cpu/bin/python - "$output" "$code" <<'PY'
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

output = Path(sys.argv[1])
(output / "shutdown_requested.json").write_text(json.dumps({
    "requested_at_utc": datetime.now(UTC).isoformat(),
    "reason": "sampling workflow failed; preserve completed arms and stop idle GPU",
    "exit_code": int(sys.argv[2]),
    "remote_results_retained": True,
    "command": "/usr/bin/shutdown",
}, ensure_ascii=False, indent=2) + "\n")
PY
    /bin/bash /usr/bin/shutdown || true
    exit "$code"
}

action=${1:?Specify preflight, generate or run}
shift
case "$action" in
    preflight)
        image_python generate_anime_four_benchmark.py preflight "$@"
        ;;
    generate)
        if (( $# > 0 )); then
            nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv
            image_python generate_anime_four_benchmark.py generate "$@"
        else
            generate_all
        fi
        ;;
    run)
        set -E
        trap stop_failed_run ERR
        workflow_state generating 0
        generate_all
        if [[ ! -s "$output/review/export_manifest.json" ]]; then
            image_python evaluate_anime_four_benchmark.py render --output "$output"
        fi
        workflow_state awaiting_export 0
        shutdown_after_export
        trap - ERR
        ;;
    *)
        printf '%s\n' 'Usage: run_anime_four_benchmark_autodl.sh {preflight|generate|run} [options]' >&2
        exit 2
        ;;
esac
