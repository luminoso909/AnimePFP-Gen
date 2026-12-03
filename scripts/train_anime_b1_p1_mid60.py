"""在冻结源码下精确恢复 B1 50M patch1 的 25k 状态并训练 Mid60 分支。"""

import argparse
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import torch
from accept_anime_six import check_checkpoint, read_json, same_stream_and_rng
from run_anime_b1 import open_anime_cache
from torch.utils.data import Subset
from train_anime_b2_p1_mid60 import (
    FINAL,
    MID_PROBABILITY,
    START,
    ParentRun,
    preflight,
    same_state,
    write_json,
)
from train_anime_six import ROOT, read_arm_config
from train_anime_six import RUNS as SIX_RUNS

from minigen._typing import JsonDict
from minigen.autoencoders.sdxl import hash_file
from minigen.commands import selected_indices
from minigen.training.checkpoint import run_identity, save_checkpoint
from minigen.training.config import build_model
from minigen.training.engine import _contract, train_flow
from minigen.training.runtime import hardware_description, resolve_device

ARM = "b1_50m_p1"
RUN = Path("artifacts/runs/anime_faces_256/b1_50m_p1_mid60_25k_30k")
BASELINE_LOCK = Path("configs/benchmark/anime_faces_v1_four_50m_30k.json")
PARENT_SHA256 = "0b51858e5780ab4f9a44cc1c0a57385bfa34ca952cd30d1d84151e927bee0576"


def read_parent(
    root: Path,
) -> ParentRun:
    """核验 25k 父状态及其已验收的 30k Uniform 对照身份。

    Args:
        root: 项目根目录。

    Raises:
        ValueError/AssertionError: 恢复状态或对照身份与冻结记录不符。
        OSError/RuntimeError: 父回执或张量无法读取。

    Results:
        ParentRun: 复用 Mid60 预检所需的父检查点和身份字段。
    """
    lock = read_json(root / BASELINE_LOCK)["candidates"][ARM]
    directory = root / SIX_RUNS / ARM
    run = read_json(directory / "run.json")
    result = read_json(directory / "result.json")
    state, metadata = check_checkpoint(directory / f"step_{START:06d}.pt", START, run)
    if (
        metadata["sha256"] != PARENT_SHA256
        or run_identity(run["contract"]) != lock["run_id"]
        or run["run_id"] != lock["run_id"]
        or run["contract"]["source_sha256"] != lock["source_sha256"]
        or run["contract"]["recipe"].get("time_mid_probability") is not None
        or result["run_id"] != run["run_id"]
        or result["attempt_id"] != run["attempt_id"]
        or result["status"] != "completed"
        or result["step"] != FINAL
        or hash_file(root / lock["checkpoint"]) != lock["checkpoint_sha256"]
    ):
        raise ValueError("The B1 patch1 Uniform lineage differs from its frozen identity")
    scope = {
        "parent_sha256": PARENT_SHA256,
        "parent_run_id": run["run_id"],
        "baseline_sha256": lock["checkpoint_sha256"],
    }
    return ParentRun(scope, directory, run, state)


def run_branch(
    root: Path,
    operation: str,
) -> JsonDict:
    """执行真实缓存零更新预检或训练独立 Mid60 分支。

    Args:
        root: 承载缓存、权重、固定模型源码和配置的项目根目录。
        operation: check 运行前向预检，train 从 25k 训练到 30k。

    Raises:
        ValueError/RuntimeError: 父训练契约、硬件、配方或完成状态不符。
        OSError: 缓存、回执或检查点无法读写。

    Results:
        JsonDict: 预检或训练结果。

    副作用:
        设置 CPU 线程数，写入本分支回执和训练状态。train 更新主干参数。
    """
    base, data = read_arm_config(root, ARM)
    torch.set_num_threads(base.cpu_threads)
    parent = read_parent(root)
    device = resolve_device(base.device, base.precision)
    source, cache, blank, identity = open_anime_cache(root, data)
    train = Subset(cache.split("train"), selected_indices(source, data, "train"))
    validation = Subset(cache.split("validation"), selected_indices(source, data, "validation"))
    model = build_model(base.model)
    original = parent.run["contract"]
    if (
        _contract(base, identity, model, device, original["initialization"]) != original
        or hardware_description(device) != parent.state["hardware"]
    ):
        raise ValueError("B1 patch1 recipe, hardware or frozen package differs from Uniform")

    directory = root / RUN
    config = replace(base, output_dir=str(directory), time_mid_probability=MID_PROBABILITY)
    if operation == "check":
        report = preflight(parent, model, train, config, device)
        write_json(directory / "preflight.json", report)
        return report

    initialization = {
        "kind": "time_sampling_fork",
        "parent_step": START,
        "parent_checkpoint_sha256": PARENT_SHA256,
        "parent_run_id": parent.run["run_id"],
        "fork_runner_sha256": hash_file(Path(__file__)),
        "restored_state": ["model", "ema", "optimizer", "scaler", "stream", "rng", "scheduler"],
    }
    contract = _contract(config, identity, model, device, initialization)
    resume = directory / "last.pt"
    if not resume.exists():
        resume = directory / "fork_025000.pt"
        # 分支更换身份字段，训练状态仍来自原 25k 快照。
        save_checkpoint(
            resume,
            parent.state
            | {
                "contract": contract,
                "config": config.to_dict(),
                "stream": parent.state["stream"] | {"data_id": run_identity(contract)},
            },
        )
    del parent
    result = train_flow(
        config,
        train,
        blank,
        identity,
        model=model,
        resume=resume,
        validation=validation,
        initialization=initialization,
    )
    if result["status"] != "completed" or result["step"] != FINAL:
        raise RuntimeError(f"B1 Mid60 stopped at {result['step']}: {result['status']}")
    return result


def accept(
    root: Path,
) -> JsonDict:
    """回读 25k 和 30k，审计恢复状态、配方及配对样本和随机流。

    Args:
        root: 承载父状态、Uniform 对照和本分支的项目根目录。

    Raises:
        ValueError/AssertionError: 恢复状态、学习率、批次、随机流或中段概率失配。
        OSError/RuntimeError: 无法读取或发布运行证据。

    Results:
        JsonDict: 正式采样可复用的验收回执。

    副作用:
        设置 CPU 线程数，写 acceptance.json。
    """
    torch.set_num_threads(2)
    parent = read_parent(root)
    directory = root / RUN
    run = read_json(directory / "run.json")
    result = read_json(directory / "result.json")
    restored, _ = check_checkpoint(directory / f"step_{START:06d}.pt", START, run)
    for key in ("model", "ema", "optimizer", "scaler", "scheduler"):
        if not same_state(parent.state[key], restored[key]):
            raise ValueError(f"B1 Mid60 restored {key} differs from 25k Uniform")
    same_stream_and_rng(parent.state, restored, "b1_mid60_25k")
    del restored

    checkpoint = directory / f"step_{FINAL:06d}.pt"
    final, metadata = check_checkpoint(checkpoint, FINAL, run)
    baseline, baseline_metadata = check_checkpoint(
        parent.directory / f"step_{FINAL:06d}.pt", FINAL, parent.run
    )
    base_contract = parent.run["contract"]
    fork_contract = final["contract"]
    initialization = fork_contract["initialization"]
    if (
        run["config"]
        != parent.run["config"]
        | {"output_dir": str(directory), "time_mid_probability": MID_PROBABILITY}
        or fork_contract
        != base_contract
        | {
            "recipe": base_contract["recipe"] | {"time_mid_probability": MID_PROBABILITY},
            "initialization": initialization,
        }
        or initialization["parent_checkpoint_sha256"] != PARENT_SHA256
        or initialization["fork_runner_sha256"] != hash_file(Path(__file__))
        or result["status"] != "completed"
        or result["step"] != FINAL
        or result["attempt_id"] != run["attempt_id"]
        or result["run_id"] != run_identity(fork_contract)
        or final["scheduler"] != baseline["scheduler"]
        or final["history"][:START] != parent.state["history"]
        or baseline["history"][:START] != parent.state["history"]
    ):
        raise ValueError("B1 Mid60 and Uniform do not share the 25k training trajectory")
    same_stream_and_rng(baseline, final, "b1_uniform_vs_mid60_30k")
    tail = final["history"][START:]
    for mid, uniform in zip(tail, baseline["history"][START:], strict=True):
        if (mid["step"], mid["samples"], mid["lr"]) != (
            uniform["step"],
            uniform["samples"],
            uniform["lr"],
        ):
            raise ValueError("B1 Mid60 and Uniform learning rate or batch length differs")
    samples = sum(row["samples"] for row in tail)
    mid_samples = sum(row["mid_time_samples"] for row in tail)
    if abs(mid_samples / samples - MID_PROBABILITY) > 0.01:
        raise ValueError("Measured time sample ratio differs from Mid60")

    report = {
        "schema": "minigen.anime_b1_p1_mid60.acceptance.v1",
        "status": "verified",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "arm": ARM,
        "parent_step": START,
        "step": FINAL,
        "training_updates": FINAL - START,
        "new_updates": FINAL - START,
        "parent_sha256": PARENT_SHA256,
        "parent_run_id": parent.run["run_id"],
        "baseline_sha256": baseline_metadata["sha256"],
        "checkpoint": str(checkpoint.relative_to(root)),
        "checkpoint_sha256": metadata["sha256"],
        "run_id": run["run_id"],
        "source_sha256": fork_contract["source_sha256"],
        "data_identity": fork_contract["data"],
        "paired_stream_and_rng": True,
        "parent_online_ema_adamw_scheduler_verified": True,
        "matched_learning_rates_and_batch_lengths": True,
        "shared_history_prefix_steps": START,
        "branch_samples": samples,
        "mid_time_samples": mid_samples,
        "observed_mid_probability": mid_samples / samples,
        "initial_learning_rate": tail[0]["lr"],
        "final_learning_rate": tail[-1]["lr"],
        "branch_seconds": final["elapsed_seconds"] - parent.state["elapsed_seconds"],
        "uniform_validation_flow_mse": baseline_metadata["validation_flow_mse"],
        "mid60_validation_flow_mse": metadata["validation_flow_mse"],
    }
    write_json(directory / "acceptance.json", report)
    return report


def main() -> None:
    """读取命令行并执行预检、训练或回读。

    副作用:
        写运行回执，向终端输出 JSON。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("check", "train", "accept"))
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    report = accept(root) if args.operation == "accept" else run_branch(root, args.operation)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
