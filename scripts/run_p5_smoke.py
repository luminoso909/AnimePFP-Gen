"""用既有 P4 检查点运行有总时限的 P5 本机工程验收，不训练或下载权重。"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

DEFAULT_BENCHMARK = Path("configs/legacy/artbench/benchmark/benchmark.json")


def run_smoke(
    root: Path,
    output: Path,
    device: str,
    max_seconds: float,
    benchmark: Path = DEFAULT_BENCHMARK,
) -> dict[str, object]:
    """以真实 CLI 顺序生成、评分、剖析和汇总，每步原子记录结果。

    Args:
        root: 含 P4 检查点的项目根目录。
        output: 新验收目录；不覆盖已有实验。
        device: cpu 或 mps，禁止本入口启动 CUDA 或训练。
        max_seconds: 所有子命令共享的执行上限，最多 1800 秒。
        benchmark: 本地冻结题库，旁边须有 lock.json；相对路径以 root 为基准。

    Raises:
        ValueError: 时限或设备不属于本机有限验收范围。
        FileExistsError: 输出目录已存在。
        FileNotFoundError: 本地题库或同目录的 lock.json 缺失，或路径不是文件。
        OSError: 目录或子进程启动失败。

    Results:
        dict: 逐命令状态、耗时、日志和未执行任务；失败不伪造指标。

    副作用:
        执行离线本机推理并写图像、特征缓存、评分和报告；不修改历史产物。
    """
    if device not in {"cpu", "mps"} or not 0 < max_seconds <= 1800:
        raise ValueError("Local smoke requires cpu/mps and at most 1800 seconds")
    root = root.resolve()
    output = root / output
    if output.exists():
        raise FileExistsError(output)
    benchmark_path = root / benchmark
    if not benchmark_path.is_file():
        raise FileNotFoundError(
            f"Local ArtBench benchmark file not found: {benchmark_path}. "
            "Restore the frozen benchmark or pass --benchmark PATH."
        )
    lock_path = benchmark_path.with_name("lock.json")
    if not lock_path.is_file():
        raise FileNotFoundError(
            f"Local ArtBench benchmark lock not found: {lock_path}. "
            "Restore the matching lock.json alongside the benchmark."
        )
    output.mkdir(parents=True)
    commands = []
    prefix = [sys.executable, "-m", "minigen", "bench"]
    for arch in ("b0", "b1", "b2"):
        folder = output / arch
        commands.append(
            prefix
            + [
                "generate",
                "--config",
                f"configs/training/p4_{arch}_resume.json",
                "--checkpoint",
                f"artifacts/runs/p4_{arch}_local/last.pt",
                "--benchmark",
                str(benchmark_path),
                "--output",
                str(folder),
                "--device",
                device,
                "--count",
                "4",
                "--batch-size",
                "2",
                "--method",
                "euler",
                "--solver-nfe",
                "10",
                "--guidance",
                "1",
                "--max-seconds",
                "300",
            ]
        )
        commands.append(
            prefix
            + [
                "score",
                "--generation",
                str(folder / "samples.json"),
                "--reference",
                str(benchmark_path),
                "--output",
                str(folder / "scores.json"),
                "--device",
                device,
                "--metrics",
                "kid",
                "cmmd",
                "clipscore",
                "lpips",
                "--batch-size",
                "4",
            ]
        )
    commands.append(
        prefix
        + [
            "score",
            "--generation",
            str(output / "b0/samples.json"),
            "--output",
            str(output / "vqa_mock.json"),
            "--metrics",
            "vqa",
            "--vqa-backend",
            "mock",
            "--device",
            "cpu",
        ]
    )
    commands.append(
        prefix
        + [
            "profile",
            "--config",
            "configs/training/p4_b0_resume.json",
            "--checkpoint",
            "artifacts/runs/p4_b0_local/last.pt",
            "--benchmark",
            str(benchmark_path),
            "--output",
            str(output / "profile.json"),
            "--device",
            device,
            "--count",
            "1",
            "--warmup",
            "1",
            "--repeats",
            "2",
        ]
    )
    commands.append(
        prefix
        + [
            "review",
            "export",
            "--generations",
            *[str(output / arch / "samples.json") for arch in ("b0", "b1", "b2")],
            "--output",
            str(output / "blind_review"),
        ]
    )
    commands.append(
        prefix
        + [
            "report",
            "--scores",
            *[str(output / a / "scores.json") for a in ("b0", "b1", "b2")],
            "--training",
            *[f"artifacts/runs/p4_{a}_local/result.json" for a in ("b0", "b1", "b2")],
            "--profiles",
            str(output / "profile.json"),
            "--output",
            str(output / "report"),
        ]
    )
    environment = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    started = perf_counter()
    entries = []
    for i, command in enumerate(commands):
        remaining = max_seconds - (perf_counter() - started)
        row = {"command": command, "status": "not_run", "log": f"command_{i:02d}.log"}
        if remaining > 0:
            before = perf_counter()
            try:
                with (output / row["log"]).open("w") as log:
                    completed = subprocess.run(
                        command,
                        cwd=root,
                        env=environment,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=remaining,
                        check=False,
                    )
                row.update(
                    returncode=completed.returncode,
                    status="completed" if completed.returncode == 0 else "failed",
                )
            except subprocess.TimeoutExpired:
                row["status"] = "time_limit"
            row["seconds"] = perf_counter() - before
        entries.append(row)
        print(json.dumps(row), flush=True)
        receipt = {
            "scope": "real_local",
            "device": device,
            "max_seconds": max_seconds,
            "elapsed_seconds": perf_counter() - started,
            "commands": entries,
            "complete": len(entries) == len(commands)
            and all(r["status"] == "completed" for r in entries),
        }
        temporary = output / "execution.json.tmp"
        temporary.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(output / "execution.json")
    return receipt


def main() -> None:
    """读取本地题库、显式设备和新输出目录，执行本机小样本验收。

    Raises:
        SystemExit: 参数错误或题库及内容锁缺失时退出 2，命令失败或未完成时退出 1。
        OSError/ValueError: 路径或资源设置错误。

    副作用:
        调用有总时限的离线推理命令并写真实执行回执。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=DEFAULT_BENCHMARK,
        help=f"Local benchmark beside lock.json, relative to --root or absolute "
        f"(default: {DEFAULT_BENCHMARK})",
    )
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--max-seconds", type=float, default=1800)
    try:
        result = run_smoke(**vars(parser.parse_args()))
    except FileNotFoundError as exc:
        parser.error(str(exc))
    raise SystemExit(0 if result["complete"] else 1)


if __name__ == "__main__":
    main()
