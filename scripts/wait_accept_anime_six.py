"""只用 CPU 等待六组最新 30k 训练完成，再原子发布完整回读验收结果。"""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ARMS = ("b1_30m_p2", "b2_30m_p2", "b1_50m_p2", "b2_50m_p2", "b1_50m_p1", "b2_50m_p1")
RUNS = Path("artifacts/runs/anime_faces_256/six_30k_v1")


def completed_attempts(
    runs: Path,
) -> dict[str, str]:
    """收集已实际完成 30k 且与最新 run.json 一致的尝试。

    Args:
        runs: 六组训练的共同运行目录。

    Raises:
        OSError/ValueError/KeyError: 已存在的回执不可读或结构不符。

    Results:
        dict: 已完成的组名到 attempt_id 的映射；不存在完成回执的组不计入。
    """
    attempts = {}
    for arm in ARMS:
        folder = runs / arm
        if not (folder / "result.json").exists():
            continue
        result = json.loads((folder / "result.json").read_text())
        run = json.loads((folder / "run.json").read_text())
        if (
            result["status"] == "completed"
            and result["step"] == result["performance"]["optimizer_steps"] == 30000
            and result["attempt_id"] == run["attempt_id"]
            and result["run_id"] == run["run_id"]
        ):
            attempts[arm] = run["attempt_id"]
    return attempts


def main() -> None:
    """锁定一个 CPU 等待器，六组完成后执行回读并发布 acceptance.json。

    Raises:
        BlockingIOError: 本轮已有验收等待器。
        AssertionError: 子程序产物不属于六组最新完成的尝试或状态不是 verified。
        OSError/ValueError/KeyError: 回执读写、子进程启动或 JSON 解析失败。
        CalledProcessError: 完整回读验收失败。

    副作用:
        持有 acceptance.lock，每 30 秒读取完成回执，CPU 执行验收器，写日志和验收结果。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    root, bundle = args.root.resolve(), args.bundle.resolve()
    runs = root / RUNS
    runs.mkdir(parents=True, exist_ok=True)
    lock = (runs / "acceptance.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    previous = None
    print(f"CPU acceptance waiter pid={os.getpid()}, bundle={bundle}", flush=True)
    while True:
        attempts = completed_attempts(runs)
        if attempts != previous:
            print(
                json.dumps({"time_utc": datetime.now(UTC).isoformat(), "completed": attempts}),
                flush=True,
            )
            previous = attempts
        if len(attempts) == len(ARMS):
            break
        time.sleep(30)
    print("All six latest attempts completed 30000 updates; starting CPU acceptance", flush=True)
    environment = os.environ.copy()
    environment.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(bundle / "src"))
    pending = runs / "acceptance.json.pending"
    with pending.open("w") as handle:
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(bundle / "scripts/accept_anime_six.py"),
                "--root",
                str(root),
            ],
            cwd=root,
            env=environment,
            stdout=handle,
            check=True,
        )
    receipt = json.loads(pending.read_text())
    assert receipt["status"] == "verified"
    assert attempts == completed_attempts(runs)
    assert {arm: data["result"]["attempt_id"] for arm, data in receipt["arms"].items()} == attempts
    pending.replace(runs / "acceptance.json")
    print(f"CPU acceptance verified and published: {runs / 'acceptance.json'}", flush=True)


if __name__ == "__main__":
    main()
