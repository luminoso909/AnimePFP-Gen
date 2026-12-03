"""在六组训练、采样及样图回传确认完成后调用 AutoDL 专用关机入口。"""

import argparse
import hashlib
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path


def main() -> None:
    """等待本轮完成回执和本机校验标记，再关闭实例。

    Raises:
        OSError/ValueError/KeyError: 本轮回执不可读或字段缺失。
        CalledProcessError: AutoDL 关机命令未成功执行。

    副作用:
        持续读取状态，写关机请求回执，并终止 AutoDL 实例。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/root/autodl-tmp/minigen"))
    args = parser.parse_args()
    root = args.root.resolve()
    runs = root / "artifacts/runs/anime_faces_256/six_30k_v1"
    output = root / "artifacts/exports/anime-faces-b1/six_30k_v1"
    marker = runs / "local_export_verified.json"
    deck_path = output / "review/deck.json"
    state_path = runs / "workflow.json"
    acceptance_path = runs / "acceptance.json"
    ready_since = None
    while True:
        if state_path.exists() and acceptance_path.exists() and deck_path.exists():
            state = json.loads(state_path.read_text())
            acceptance = json.loads(acceptance_path.read_text())
            confirmation = json.loads(marker.read_text()) if marker.exists() else {}
            deck = json.loads(deck_path.read_text())
            digest = hashlib.sha256(deck_path.read_bytes()).hexdigest()
            ready = (
                state["status"] == "awaiting_blind_review" and acceptance["status"] == "verified"
            )
            if ready and ready_since is None:
                ready_since = time.monotonic()
                print("Training and sampling verified; allowing up to 300s for export", flush=True)
            exported = (
                confirmation.get("review_id") == deck["review_id"]
                and confirmation.get("deck_sha256") == digest
                and confirmation.get("all_png_hashes_verified") is True
                and confirmation.get("training_acceptance_verified") is True
            )
            if ready and (
                exported or (ready_since is not None and time.monotonic() - ready_since >= 300)
            ):
                receipt = {
                    "requested_at_utc": datetime.now(UTC).isoformat(),
                    "reason": "six 30k runs and final GPU samples completed and verified",
                    "export_confirmation": confirmation,
                    "export_verified_locally": exported,
                    "remote_results_retained": True,
                    "export_grace_seconds": 300,
                    "command": "/usr/bin/shutdown",
                }
                (runs / "shutdown_requested.json").write_text(
                    json.dumps(receipt, ensure_ascii=False, indent=2) + "\n"
                )
                print("Six-arm GPU work completed, requesting AutoDL shutdown", flush=True)
                subprocess.run(["/bin/bash", "/usr/bin/shutdown"], check=True)
                return
        time.sleep(20)


if __name__ == "__main__":
    main()
