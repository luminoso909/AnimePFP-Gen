# ruff: noqa: F722
"""以 Uniform 的原始随机初始化训练 B2 patch1 DINOv2 REPA，并核对配对条件。"""

import argparse
import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from accept_anime_six import check_checkpoint, same_stream_and_rng
from cache_anime_repa_dinov2 import verify_cache
from jaxtyping import Float
from run_anime_b1 import open_anime_cache
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import Subset
from train_anime_b2_p1_mid60 import same_state, write_json
from train_anime_p1_repa import verify_frozen_source
from train_anime_six import CONFIG_DIR, ROOT, initial_model, read_arm_config
from train_anime_six import RUNS as SIX_RUNS

from minigen._typing import Checkpoint, JsonDict
from minigen.autoencoders.sdxl import hash_file
from minigen.commands import selected_indices
from minigen.contracts import Condition
from minigen.data.stateful import StatefulBatchStream
from minigen.models.hybrid_dit import HybridDiT
from minigen.objectives.flow import drop_condition, flow_interpolate, flow_loss
from minigen.training.checkpoint import run_identity
from minigen.training.config import TrainConfig, learning_rate_for_step
from minigen.training.engine import _contract, train_flow
from minigen.training.runtime import autocast_context, hardware_description, resolve_device

ARM = "b2_50m_p1"
RUNS = SIX_RUNS.parent / "b2_50m_p1_repa_zero_dinov2_l12"
BASELINE = SIX_RUNS / ARM
SCOPE = Path("configs/benchmark/anime_faces_v1_four_50m_30k.json")
MILESTONES = (10000, 20000, 30000)
FINAL = MILESTONES[-1]
WEIGHT = 0.10
STUDENT_BLOCK = 5
TEACHER_BLOCK = 12
TEACHER_GRID = 24
TEACHER_DIM = 768


class Reference(NamedTuple):
    """已验收的 Uniform 运行、里程碑摘要和 30k 状态。"""

    run: JsonDict
    snapshots: dict[int, JsonDict]
    state: Checkpoint


class PatchAlignment:
    """按训练样本对齐 B2 双流末端与冻结 DINOv2 的干净图 patch。"""

    def __init__(
        self,
        teacher: np.memmap,
        ordered_ids: Sequence[str],
        projector: nn.Module,
    ) -> None:
        """保存经行序验证的教师数组和训练专用投影头。

        Args:
            teacher: 只读 FP16 教师 patch 数组，按训练清单排列。
            ordered_ids: 教师行对应的训练样本 ID。
            projector: 将 B2 隐藏宽度投影到 768 维的独立 MLP。
        """
        self.teacher = teacher
        self.rows = {sample_id: index for index, sample_id in enumerate(ordered_ids)}
        self.projector = projector

    def __call__(
        self,
        model: nn.Module,
        noisy: Float[Tensor, "b c_z h_z w_z"],
        times: Float[Tensor, " b"],
        condition: Condition,
        target: Float[Tensor, "b c_z h_z w_z"],
        sample_ids: Sequence[str],
    ) -> tuple[Float[Tensor, ""], Float[Tensor, ""]]:
        """返回同一次 B2 前向的 Flow 损失和加权 REPA 损失。

        Args:
            model: 5 个双流块的 B2 patch1 主干。
            noisy: 原 Flow 配方的带噪 latent。
            times: Uniform Flow 时间。
            condition: 已替换 CFG 空条件的文本表示和掩码。
            target: 原配方速度目标。
            sample_ids: 本微批的有序样本 ID。

        Raises:
            ValueError: 主干或辅助路径的图像网格不符。
            KeyError: 教师缓存缺少样本行。

        Results:
            tuple: 未加权 Flow MSE，以及乘以 0.10 的空间余弦距离。
        """
        if not isinstance(model, HybridDiT) or len(model.double_blocks) != STUDENT_BLOCK:
            raise ValueError("Expected five-block B2 image stream")
        prediction, tokens = model.forward_with_image_tokens(noisy, times, condition)
        if tokens.shape[1] != 32 * 32:
            raise ValueError("Expected B2 patch1's full 32 by 32 grid")
        grid = tokens.float().transpose(1, 2).reshape(len(noisy), -1, 32, 32)
        resized = F.interpolate(
            grid,
            size=(TEACHER_GRID, TEACHER_GRID),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        projected = self.projector(resized.flatten(2).transpose(1, 2)).float()
        rows = [self.rows[sample_id] for sample_id in sample_ids]
        teacher = torch.from_numpy(self.teacher[rows]).to(projected.device, dtype=torch.float32)
        auxiliary = 1 - F.cosine_similarity(projected, teacher, dim=-1).mean()
        return flow_loss(prediction, target), WEIGHT * auxiliary


def read_reference(
    root: Path,
) -> Reference:
    """从冻结评测范围和原验收材料核对 Uniform 30k 身份。

    Args:
        root: 含六组训练产物与原评测范围的项目根目录。

    Raises:
        OSError/ValueError/KeyError/AssertionError: 校验和、运行状态或快照不符合原验收。

    Results:
        Reference: 独立验证后的参考运行、三个快照摘要及最后一份完整状态。
    """
    scope = json.loads((root / SCOPE).read_text())
    spec = scope["candidates"][ARM]
    acceptance = root / scope["training_acceptance"]
    if hash_file(acceptance) != scope["training_acceptance_sha256"]:
        raise ValueError("Original Uniform acceptance digest changed")
    accepted = json.loads(acceptance.read_text())
    arm = accepted["arms"][ARM]
    snapshots = {
        row["step"]: row for row in arm["snapshots"] if row["file"] == f"step_{row['step']:06d}.pt"
    }
    directory = root / BASELINE
    run = json.loads((directory / "run.json").read_text())
    result = json.loads((directory / "result.json").read_text())
    path = root / spec["checkpoint"]
    init = run["contract"]["initialization"]
    if (
        accepted["status"] != "verified"
        or run["run_id"] != spec["run_id"]
        or run_identity(run["contract"]) != run["run_id"]
        or run["contract"]["source_sha256"] != spec["source_sha256"]
        or run["contract"]["recipe"].get("time_mid_probability") is not None
        or init["kind"] != "random"
        or init["seed"] != 42
        or result != arm["result"]
        or result["run_id"] != run["run_id"]
        or result["attempt_id"] != run["attempt_id"]
        or result["status"] != "completed"
        or result["step"] != FINAL
        or path != directory / f"step_{FINAL:06d}.pt"
        or spec["checkpoint_sha256"] != snapshots[FINAL]["sha256"]
    ):
        raise ValueError("Uniform run differs from the frozen 30k comparison")
    state, metadata = check_checkpoint(path, FINAL, run)
    if metadata != snapshots[FINAL]:
        raise ValueError("Uniform 30k checkpoint differs from its acceptance record")
    return Reference(run, snapshots, state)


def first_batch(
    train: Subset,
    blank: Condition,
    config: TrainConfig,
    device: torch.device,
    run_id: str,
) -> tuple[
    Float[Tensor, "b c_z h_z w_z"],
    Float[Tensor, " b"],
    Condition,
    Float[Tensor, "b c_z h_z w_z"],
    Sequence[str],
    JsonDict,
]:
    """重放引擎第一有效批次的训练样本、噪声、时间和条件丢弃。

    Args:
        train: 与冻结配方一致的真实训练缓存子集。
        blank: 原空 Tag 特征和掩码。
        config: Uniform 配方的初始化及批次配置。
        device: 用于执行真实零更新检查的 CUDA 设备。
        run_id: 数据流的恢复身份，不改变随机排列。

    Results:
        tuple: 第一批带噪 latent、时间、替换后的条件、速度目标、样本 ID 和配对摘要。
    """
    stream = StatefulBatchStream(
        train, config.batch_size * config.grad_accum, data_id=run_id, seed=config.seed
    )
    batch = next(stream)
    # 与引擎一致：在 CPU 按整批噪声、时间、CFG 掩码的固定顺序抽样。
    rng = torch.Generator(device="cpu").manual_seed(config.seed)
    latent = batch.latent.detach().float().to(device)
    noise = torch.randn(latent.shape, generator=rng)
    times = torch.rand(len(latent), generator=rng)
    dropped = torch.rand(len(latent), generator=rng) < config.condition_dropout
    condition = drop_condition(
        Condition(batch.text.detach(), batch.mask).to(device), blank.to(device), dropped.to(device)
    )
    noisy, target = flow_interpolate(latent, noise.to(device), times.to(device))
    identity = {
        "sample_ids_sha256": hashlib.sha256(json.dumps(list(batch.sample_id)).encode()).hexdigest(),
        "noise_sha256": hashlib.sha256(noise.numpy().tobytes()).hexdigest(),
        "times_sha256": hashlib.sha256(times.numpy().tobytes()).hexdigest(),
        "cfg_mask_sha256": hashlib.sha256(dropped.numpy().tobytes()).hexdigest(),
        "cfg_dropped": int(dropped.sum()),
        "samples": len(latent),
    }
    return noisy, times.to(device), condition, target, batch.sample_id, identity


def nonzero_gradient_norm(
    gradients: Sequence[Tensor | None],
    name: str,
) -> float:
    """确认相应参数组的梯度存在、有限、且整体非零。

    Args:
        gradients: 一组参数的 autograd.grad 结果，未经过该目标的参数为 None。
        name: 目标和参数组的诊断名称。

    Raises:
        ValueError: 没有有效梯度、含非有限值或整体为零。

    Results:
        float: 对存在梯度的参数求组合 L2 范数。
    """
    norms = [gradient.detach().float().norm() for gradient in gradients if gradient is not None]
    norm = float(torch.stack(norms).norm()) if norms else 0.0
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError(f"Missing, zero, or nonfinite preflight gradient: {name}")
    return norm


def preflight(
    reference: Reference,
    config: TrainConfig,
    device: torch.device,
    train: Subset,
    blank: Condition,
    model: nn.Module,
    alignment: PatchAlignment,
    contract: JsonDict,
) -> JsonDict:
    """重放原 Uniform 第一有效批次，分开验证 Flow 与 REPA 的梯度。

    Args:
        reference: 原 Uniform 接受的运行与历史。
        config: B2 30k 配方，输出目录为新分支。
        device: 与原训练配对的 CUDA 设备。
        train: 与原训练同序的真实缓存。
        blank: 冻结文本编码器的独立空条件。
        model: 原始随机初始化的 B2 主干。
        alignment: 教师缓存对齐和新投影头。
        contract: 将用于正式训练和恢复的完整契约。

    Raises:
        ValueError: 随机流、第一步损失、梯度或配方不配对。

    Results:
        JsonDict: 含第一步历史实测一致性与梯度的零更新回执。

    副作用:
        将模型和头移动到 CUDA；不构造优化器或更新参数。
    """
    model.to(device).train()
    projector = alignment.projector.to(device).train()
    noisy, times, condition, target, ids, batch_identity = first_batch(
        train, blank, config, device, reference.run["run_id"]
    )
    *_, paired_identity = first_batch(train, blank, config, device, run_identity(contract))
    if paired_identity != batch_identity:
        raise ValueError("Uniform and REPA draw different first inputs")

    # 原日志每次更新聚合全部微批。第一批重放与旧记录直接比对，额外核对一个真实微批梯度。
    old_first = reference.state["history"][0]
    replay_loss = 0.0
    first_micro = None
    first_lr = learning_rate_for_step(config, 0)
    for start in range(0, len(ids), config.batch_size):
        stop = min(start + config.batch_size, len(ids))
        micro = Condition(condition.features[start:stop], condition.mask[start:stop])
        with torch.no_grad(), autocast_context(device, config.precision):
            flow = flow_loss(model(noisy[start:stop], times[start:stop], micro), target[start:stop])
        replay_loss += float(flow * (stop - start) / len(ids))
        if start == 0:
            first_micro = float(flow)
    if (
        first_lr != old_first["lr"]
        or len(ids) != old_first["samples"]
        or old_first["step"] != 1
        or not math.isclose(replay_loss, old_first["loss"], rel_tol=1e-6, abs_tol=1e-7)
    ):
        raise ValueError(
            f"Uniform first-step loss does not replay: {replay_loss} vs {old_first['loss']}"
        )

    stop = config.batch_size
    micro = Condition(condition.features[:stop], condition.mask[:stop])
    with autocast_context(device, config.precision):
        flow, aux = alignment(model, noisy[:stop], times[:stop], micro, target[:stop], ids[:stop])
    if (
        not torch.isfinite(flow + aux).item()
        or first_micro is None
        or not math.isclose(float(flow.detach()), first_micro, rel_tol=1e-6, abs_tol=1e-7)
    ):
        raise ValueError(
            "REPA changed the first-microbatch Flow forward or returned nonfinite loss"
        )
    trunk = tuple(model.parameters())
    head = tuple(projector.parameters())
    flow_gradients = torch.autograd.grad(flow, trunk, retain_graph=True, allow_unused=True)
    flow_norm = nonzero_gradient_norm(flow_gradients, "Flow/main")
    del flow_gradients
    gradients = torch.autograd.grad(aux, trunk + head, allow_unused=True)
    return {
        "schema": "minigen.anime_b2_p1_repa_zero.preflight.v1",
        "status": "passed",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "step": 0,
        "optimizer_updates": 0,
        "run_id": run_identity(contract),
        "baseline_run_id": reference.run["run_id"],
        "baseline_sha256": reference.snapshots[FINAL]["sha256"],
        "initial_state_sha256": contract["initialization"]["initial_state_sha256"],
        "batch": batch_identity,
        "uniform_first_logged_flow_loss": old_first["loss"],
        "uniform_first_replayed_flow_loss": replay_loss,
        "first_learning_rate": first_lr,
        "first_microbatch_flow_loss": float(flow.detach()),
        "first_microbatch_weighted_aux_loss": float(aux.detach()),
        "flow_backbone_grad_norm": flow_norm,
        "repa_backbone_grad_norm": nonzero_gradient_norm(gradients[: len(trunk)], "REPA/main"),
        "repa_projector_grad_norm": nonzero_gradient_norm(
            gradients[len(trunk) :], "REPA/projector"
        ),
        "hardware": hardware_description(device),
        "torch": str(torch.__version__),
        "precision": config.precision,
    }


def run_branch(
    root: Path,
    operation: str,
    resume: Path | None,
) -> JsonDict:
    """在独立运行目录验证或训练固定的 step-0 REPA 配方。

    Args:
        root: 项目与已验证数据、权重所在的根目录。
        operation: check 零更新验证，或 train 执行正式优化。
        resume: 仅 train 可指定本轮 last.pt。

    Raises:
        OSError/ValueError/RuntimeError: 数据、环境、预检、恢复或训练不符。

    Results:
        JsonDict: 预检或完整训练回执。

    副作用:
        验证时写预检回执。train 进入原引擎并更新主干、EMA 和投影头。
    """
    base, data = read_arm_config(root, ARM)
    torch.set_num_threads(base.cpu_threads)
    reference = read_reference(root)
    original = reference.run["contract"]
    verify_frozen_source(root, original["source_sha256"])
    device = resolve_device(base.device, base.precision)
    source, cache, blank, identity = open_anime_cache(root, data)
    train = Subset(cache.split("train"), selected_indices(source, data, "train"))
    validation = Subset(cache.split("validation"), selected_indices(source, data, "validation"))
    model, initial_sha = initial_model(base, ARM)
    initialization = {
        "kind": "random",
        "seed": base.seed,
        "initial_state_sha256": initial_sha,
        "runner_sha256": hash_file(root / "scripts/train_anime_six.py"),
        "config_sha256": hash_file(root / CONFIG_DIR / f"{ARM}.json"),
    }
    expected = _contract(base, identity, model, device, initialization)
    if (
        expected | {"source_sha256": original["source_sha256"]} != original
        or hardware_description(device) != reference.run["hardware"]
    ):
        raise ValueError("Original B2 initialization, data, recipe, Torch or GPU differs")

    ordered_ids = [row["sample_id"] for row in source.records["train"]]
    teacher, teacher_identity = verify_cache(root, ordered_ids, source.identity["manifest_sha256"])
    hidden = base.model["hidden_size"]
    # 头的随机初始化与主干、训练抽样使用隔离的 Torch CPU 随机流。
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(base.seed)
        projector = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, TEACHER_DIM)
        )
    directory = root / RUNS
    config = replace(base, output_dir=str(directory))
    alignment = PatchAlignment(teacher, ordered_ids, projector)
    initialization = initialization | {
        "zero_repa_runner_sha256": hash_file(Path(__file__)),
        "baseline_run_id": reference.run["run_id"],
        "baseline_sha256": reference.snapshots[FINAL]["sha256"],
        "repa": {
            "start_step": 0,
            "weight": WEIGHT,
            "student_block": STUDENT_BLOCK,
            "teacher_block": TEACHER_BLOCK,
            "resample": "bilinear_antialias_32_to_24_align_corners_false",
            "projector": [hidden, hidden, TEACHER_DIM],
            "projector_seed": base.seed,
            "projector_optimizer": "independent_adamw",
            "teacher": teacher_identity,
        },
    }
    contract = _contract(config, identity, model, device, initialization, projector)
    receipt_path = directory / "preflight.json"
    if operation == "check":
        receipt = preflight(reference, config, device, train, blank, model, alignment, contract)
        write_json(receipt_path, receipt)
        return receipt

    receipt = json.loads(receipt_path.read_text())
    if (
        receipt["status"] != "passed"
        or receipt["optimizer_updates"] != 0
        or receipt["run_id"] != run_identity(contract)
        or receipt["baseline_run_id"] != reference.run["run_id"]
        or receipt["baseline_sha256"] != reference.snapshots[FINAL]["sha256"]
        or receipt["hardware"] != hardware_description(device)
    ):
        raise ValueError("Step-zero preflight is not valid for the current paired run")
    if resume is not None and resume != directory / "last.pt":
        raise ValueError("Exact continuation uses this run's latest last.pt")
    del reference
    report = train_flow(
        config,
        train,
        blank,
        identity,
        model=model,
        resume=resume,
        validation=validation,
        initialization=initialization,
        microbatch_loss=alignment,
        auxiliary_module=projector,
    )
    if report["status"] != "completed" or report["step"] != FINAL:
        raise RuntimeError(f"Step-zero REPA stopped at {report['step']}: {report['status']}")
    return report


def accept(
    root: Path,
) -> JsonDict:
    """回读三份 REPA 里程碑并逐步核对 Uniform 的配对信息。

    Args:
        root: 训练记录与冻结对照所在根目录。

    Raises:
        OSError/ValueError/AssertionError: 预检、终点或各快照配对不符。

    Results:
        JsonDict: 含三份快照摘要的配对训练验收，可供后续采样和盲评复核。

    副作用:
        初次验收时原子写入 acceptance.json。再次验收保留已发布文件的身份。
    """
    torch.set_num_threads(2)
    reference = read_reference(root)
    original = reference.run["contract"]
    directory = root / RUNS
    run = json.loads((directory / "run.json").read_text())
    result = json.loads((directory / "result.json").read_text())
    receipt = json.loads((directory / "preflight.json").read_text())
    contract = run["contract"]
    init = contract["initialization"]
    repa = init["repa"]
    if (
        run_identity(contract) != run["run_id"]
        or result["run_id"] != run["run_id"]
        or result["attempt_id"] != run["attempt_id"]
        or result["status"] != "completed"
        or result["step"] != FINAL
        or receipt["status"] != "passed"
        or receipt["optimizer_updates"] != 0
        or receipt["run_id"] != run["run_id"]
        or run["hardware"] != reference.run["hardware"]
        or any(
            contract[key] != original[key]
            for key in ("recipe", "data", "model_class", "tensors", "torch", "device")
        )
        or any(init[key] != value for key, value in original["initialization"].items())
        or init["baseline_run_id"] != reference.run["run_id"]
        or init["baseline_sha256"] != reference.snapshots[FINAL]["sha256"]
        or (repa["start_step"], repa["weight"], repa["student_block"], repa["teacher_block"])
        != (0, WEIGHT, STUDENT_BLOCK, TEACHER_BLOCK)
    ):
        raise ValueError("Step-zero REPA result or original pairing identity is inconsistent")

    snapshots = []
    for step in MILESTONES:
        name = f"step_{step:06d}.pt"
        state, metadata = check_checkpoint(directory / name, step, run)
        if step == FINAL:
            baseline = reference.state
        else:
            baseline, original_metadata = check_checkpoint(
                root / BASELINE / name, step, reference.run
            )
            if original_metadata != reference.snapshots[step]:
                raise ValueError(f"Uniform step {step} does not match its acceptance record")
        same_stream_and_rng(baseline, state, f"B2 Uniform vs REPA at {step}")
        projector_state = state["auxiliary"]["model"]
        projector_tensors = {
            key: [list(tensor.shape), str(tensor.dtype)] for key, tensor in projector_state.items()
        }
        if (
            state["scheduler"] != baseline["scheduler"]
            or {float(entry["step"]) for entry in state["auxiliary"]["optimizer"]["state"].values()}
            != {step}
            or projector_tensors != contract["auxiliary_tensors"]
            or not all(
                math.isfinite(row["flow_loss"]) and math.isfinite(row["aux_loss"])
                for row in state["history"]
            )
            or any(
                a["lr"] != b["lr"] or a["samples"] != b["samples"]
                for a, b in zip(state["history"], baseline["history"], strict=True)
            )
            or not math.isclose(
                state["history"][0]["flow_loss"],
                baseline["history"][0]["loss"],
                rel_tol=1e-6,
                abs_tol=1e-7,
            )
        ):
            raise ValueError(
                f"REPA losses, projector, or Uniform batch/scheduler mismatch at {step}"
            )
        snapshots.append(metadata)
    last, _ = check_checkpoint(directory / "last.pt", FINAL, run)
    same_stream_and_rng(state, last, "B2 REPA final snapshot vs last")
    if any(
        not same_state(state[key], last[key])
        for key in ("model", "ema", "optimizer", "auxiliary", "scheduler", "history")
    ):
        raise ValueError("Final numbered snapshot and last.pt have different training states")

    report = {
        "schema": "minigen.anime_b2_p1_repa_zero.acceptance.v1",
        "status": "verified",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "arm": ARM,
        "step": FINAL,
        "training_updates": FINAL,
        "baseline_run_id": reference.run["run_id"],
        "baseline_sha256": reference.snapshots[FINAL]["sha256"],
        "run_id": run["run_id"],
        "source_sha256": contract["source_sha256"],
        "data_identity": contract["data"],
        "checkpoint": str(RUNS / snapshots[-1]["file"]),
        "checkpoint_sha256": snapshots[-1]["sha256"],
        "snapshots": snapshots,
        "matched_initialization": True,
        "matched_first_flow_loss": True,
        "matched_learning_rates_and_batch_lengths": True,
        "paired_stream_and_rng": True,
        "paired_steps": list(MILESTONES),
        "projector_optimizer_updates": FINAL,
        "samples_seen": snapshots[-1]["samples_seen"],
        "uniform_validation_flow_mse": reference.snapshots[FINAL]["validation_flow_mse"],
        "repa_validation_flow_mse": snapshots[-1]["validation_flow_mse"],
        "elapsed_seconds": result["elapsed_seconds"],
        "repa": repa,
    }
    accepted_path = directory / "acceptance.json"
    if accepted_path.exists():
        previous = json.loads(accepted_path.read_text())
        if previous != report | {"checked_at_utc": previous["checked_at_utc"]}:
            raise ValueError("Recomputed training acceptance differs from the published receipt")
        return previous
    write_json(accepted_path, report)
    return report


def main() -> None:
    """执行零更新真实 CUDA 检查、正式 30k 训练或独立快照验收。

    副作用:
        读取命令行参数，执行所选阶段并打印结构化回执。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("check", "train", "accept"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.resume is not None and args.operation != "train":
        parser.error("--resume is for train only")
    root = args.root.resolve()
    if args.operation == "accept":
        report = accept(root)
    else:
        resume = (root / args.resume).resolve() if args.resume is not None else None
        report = run_branch(root, args.operation, resume)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
