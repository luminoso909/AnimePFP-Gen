"""监看六组正式训练，遇到显存竞争时降低并发并从最近完整检查点继续。"""

import argparse
import fcntl
import json
import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

ARMS = ("b1_30m_p2", "b2_30m_p2", "b1_50m_p2", "b2_50m_p2", "b1_50m_p1", "b2_50m_p1")
RUNS = Path("artifacts/runs/anime_faces_256/six_30k_v1")


def completed(
    directory: Path,
) -> bool:
    """判断当前分支的完成回执是否属于本次最新运行。

    Args:
        directory: 一个正式训练分支的运行目录。

    Raises:
        OSError/ValueError/KeyError: 已存在的回执无法读取或结构不符。

    Results:
        bool: 实际完成 30,000 步且 attempt 与最新运行一致时为 True。
    """
    result_path = directory / "result.json"
    if not result_path.exists():
        return False
    result = json.loads(result_path.read_text())
    run = json.loads((directory / "run.json").read_text())
    return (
        result["status"] == "completed"
        and result["step"] == 30000
        and result["attempt_id"] == run["attempt_id"]
    )


def last_metric(
    directory: Path,
) -> dict[str, object]:
    """从日志末尾提取最近完成的一次更新，避免重复读取全量历史。

    Args:
        directory: 当前训练分支。

    Raises:
        OSError/ValueError: 日志读取或 JSON 解码失败。

    Results:
        dict: 最近完整日志行，尚未产生日志时为空。
    """
    path = directory / "metrics.jsonl"
    if not path.exists() or path.stat().st_size == 0:
        return {}
    with path.open("rb") as handle:
        handle.seek(max(0, path.stat().st_size - 8192))
        lines = handle.read().splitlines()
    for line in reversed(lines):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    return {}


def main() -> None:
    """持续调度已授权的训练，全部完成后逐组生成最终评测图。

    Raises:
        OSError/ValueError/RuntimeError/CalledProcessError: 执行环境或作业失败且重试后仍未恢复。
        BlockingIOError: 同一工作流已有监看进程。

    副作用:
        启动训练与采样进程，按运行结果续训，写状态、事件和各进程日志。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    root, bundle = args.root.resolve(), args.bundle.resolve()
    os.chdir(root)
    runs = root / RUNS
    runs.mkdir(parents=True, exist_ok=True)
    launcher = bundle / "scripts/run_anime_six_autodl.sh"
    lock = (runs / "workflow.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    active: dict[str, tuple[subprocess.Popen[bytes], TextIO]] = {}
    pending = [arm for arm in ARMS if not completed(runs / arm)]
    attempts = dict.fromkeys(ARMS, 0)
    cap = 6
    started = datetime.now(UTC).isoformat()
    events = runs / "events.jsonl"
    state: dict[str, object] = {
        "status": "training",
        "started_at_utc": started,
        "pid": os.getpid(),
        "active": {},
        "pending": pending,
    }
    try:
        while pending or active:
            for arm, (process, log) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                log.close()
                del active[arm]
                if completed(runs / arm):
                    event = {"event": "completed", "arm": arm, "exit_code": code}
                else:
                    tail = (runs / f"{arm}.log").read_text(errors="replace")[-16000:]
                    oom = "out of memory" in tail.lower()
                    cap = (3 if cap == 6 else 2) if oom else cap
                    if attempts[arm] >= 3:
                        raise RuntimeError(
                            f"{arm} failed repeatedly; inspect {runs / f'{arm}.log'}"
                        )
                    pending.append(arm)
                    event = {
                        "event": "retry",
                        "arm": arm,
                        "exit_code": code,
                        "oom": oom,
                        "parallel_limit": cap,
                        "log_tail": tail[-2000:],
                    }
                event["time_utc"] = datetime.now(UTC).isoformat()
                with events.open("a") as handle:
                    handle.write(json.dumps(event) + "\n")
                print(json.dumps(event), flush=True)
            while pending and len(active) < cap:
                arm = pending.pop(0)
                attempts[arm] += 1
                log = (runs / f"{arm}.log").open("a")
                process = subprocess.Popen(
                    ["bash", str(launcher), "train-arm", arm],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                )
                active[arm] = process, log
                print(f"Started {arm}, pid={process.pid}, attempt={attempts[arm]}", flush=True)
                time.sleep(3)
            state = {
                "status": "training",
                "started_at_utc": started,
                "pid": os.getpid(),
                "time_utc": datetime.now(UTC).isoformat(),
                "parallel_limit": cap,
                "active": {arm: process.pid for arm, (process, _) in active.items()},
                "pending": pending,
                "arms": {arm: last_metric(runs / arm) for arm in ARMS},
            }
            temporary = runs / "workflow.json.pending"
            temporary.write_text(json.dumps(state, indent=2) + "\n")
            temporary.replace(runs / "workflow.json")
            if pending or active:
                time.sleep(30)
        state["status"] = "sampling"
        (runs / "workflow.json").write_text(json.dumps(state, indent=2) + "\n")
        for arm in ARMS:
            with (runs / f"sample_{arm}.log").open("a") as log:
                subprocess.run(
                    ["bash", str(launcher), "sample-arm", arm],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        with (runs / "render.log").open("a") as log:
            subprocess.run(
                ["bash", str(launcher), "render"],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        state.update(status="awaiting_blind_review", finished_at_utc=datetime.now(UTC).isoformat())
        (runs / "workflow.json").write_text(json.dumps(state, indent=2) + "\n")
        print("All six training arms and anonymous sampling completed", flush=True)
    finally:
        # 已启动的子进程继续保存正式检查点，后续监看可根据各分支回执重新接续。
        for _, log in active.values():
            log.close()
        lock.close()


if __name__ == "__main__":
    main()
