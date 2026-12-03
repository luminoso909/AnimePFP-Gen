#!/usr/bin/env bash
# Copy the evaluation results and publish the export verification receipt.
set -euo pipefail
cd "$(dirname "$0")/.."
remote=/root/autodl-tmp/minigen
output=artifacts/exports/anime-faces-b1/b2_p1_mid60_benchmark
run=artifacts/runs/anime_faces_256/b2_50m_p1_mid60_25k_30k
failed_connections=0
while :; do
    if state=$(ssh -o BatchMode=yes -o ConnectTimeout=8 autodl "cd '$remote' && if test -s '$output/workflow.json'; then cat '$output/workflow.json'; elif kill -0 \"\$(cat '$run/workflow.pid')\" 2>/dev/null; then printf '%s' running; else printf '%s' exited; fi"); then
        failed_connections=0
        if [[ "$state" == *awaiting_export* ]]; then break; fi
        if [[ "$state" == exited ]]; then
            printf '%s\n' 'Remote workflow exited before export. Check the workflow log.' >&2
            exit 1
        fi
    else
        failed_connections=$((failed_connections + 1))
        if (( failed_connections >= 10 )); then exit 1; fi
    fi
    sleep 20
done

mkdir -p "$output" "$run"
rsync -az "autodl:$remote/$output/" "$output/"
rsync -az --include='/acceptance.json' --include='/metrics.jsonl' --include='/preflight.json' \
    --include='/result.json' --include='/run.json' --include='/workflow.log' --exclude='*' \
    "autodl:$remote/$run/" "$run/"
PYTHONPATH=scripts:src .venv/bin/python scripts/evaluate_anime_b2_p1_mid60.py verify-export > "$output/export_receipt.json"
.venv/bin/python - "$output" <<'PY'
import json
import sys
from pathlib import Path

output = Path(sys.argv[1])
receipt = json.loads((output / "export_receipt.json").read_text())
workflow = json.loads((output / "workflow.json").read_text())
if (receipt["export_manifest_sha256"] != workflow["manifest_sha256"]
        or not receipt["all_png_hashes_verified"]
        or receipt["generation_png_count"] != 512
        or receipt["anonymous_card_count"] != 208):
    raise ValueError("Mid60 export does not match the verified remote workflow")
marker = receipt | {"manifest_sha256": workflow["manifest_sha256"], "all_file_hashes_verified": True}
(output / "local_export_verified.json").write_text(json.dumps(marker, indent=2) + "\n")
PY
rsync -az "$output/local_export_verified.json" "autodl:$remote/$output/local_export_verified.json"
printf '%s\n' 'Export verified. Verification receipt uploaded.'
