#!/usr/bin/env bash
# 只采样原里程碑，报告回传确认后自动关闭实例。
set -euo pipefail
cd /root/autodl-tmp/minigen
export PYTHONPATH="$PWD/artifacts/exports/anime-faces-b1/six_30k_code/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
output=artifacts/exports/anime-faces-b1/b2_p1_milestones_10k_20k_30k
mkdir -p "$output"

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

nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv
image_python scripts/generate_anime_b2_milestones.py
image_python scripts/report_anime_b2_milestones.py
.venv-cpu/bin/python - "$output" <<'PY'
import hashlib
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

output = Path(sys.argv[1])
manifest = output / "report_manifest.json"
manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
state = {"status": "awaiting_export", "manifest_sha256": manifest_sha,
         "time_utc": datetime.now(UTC).isoformat(), "training_updates": 0}
(output / "workflow.json").write_text(json.dumps(state, indent=2) + "\n")
deadline = time.monotonic() + 300
exported = False
while time.monotonic() < deadline:
    marker = output / "local_export_verified.json"
    if marker.exists():
        verified = json.loads(marker.read_text())
        exported = (verified.get("manifest_sha256") == manifest_sha
                    and verified.get("image_count") == 48
                    and verified.get("all_file_hashes_verified") is True)
    if exported:
        break
    time.sleep(5)
(output / "shutdown_requested.json").write_text(json.dumps({
    "time_utc": datetime.now(UTC).isoformat(),
    "reason": "milestone sampling and report complete",
    "export_verified": exported, "export_grace_seconds": 300,
}, indent=2) + "\n")
subprocess.run(["/bin/bash", "/usr/bin/shutdown"], check=True)
PY
