"""为第 0 步 REPA 消融生成三个开发里程碑和原 208 题的同噪盲评。"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import shutil
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING

from evaluate_anime_four_benchmark import (
    BENCHMARK,
    RUBRIC,
    SEEDS,
    digest,
    freeze,
    locked_inputs,
    read_json,
    render,
    report,
    reveal,
    write_new_json,
)
from evaluate_anime_p1_time_repa import SHARED
from score_anime_scale_benchmark import PRIMARY_THRESHOLDS

from minigen._typing import JsonDict

if TYPE_CHECKING:
    from torch import nn

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path("artifacts/exports/anime-faces-b1/b2_p1_repa_zero")
SCOPE = Path("configs/evaluation/anime_b2_p1_repa_zero.json")
UNIFORM_DEV_SCOPE = Path("configs/evaluation/anime_b2_p1_milestones.json")
STEPS = (10000, 20000, 30000)
ARMS = ("uniform", "repa_zero")
ARM = "b2_50m_p1"
RECORD_FIELDS = ("id", "seed", "endpoint", "prompt", "noise_index", "noise_sha256", "image_path")
DEV_RECORD_FIELDS = ("index", "sample_id", "caption", "noise_sha256", "image_path")


def read_scope(
    root: Path,
) -> tuple[JsonDict, JsonDict]:
    """核对预登记的题库、评分量表和同架构对照范围。

    Args:
        root: 由操作者指定的 AnimePFP-Gen 项目根目录。

    Raises:
        OSError/ValueError: 冻结资料不可读或评测口径不符。

    Results:
        tuple: 本次独立范围与原 208 题题库。
    """
    scope, benchmark = read_json(root / SCOPE), read_json(root / BENCHMARK)
    if (
        scope["schema"] != "minigen.anime_faces.b2_p1_repa_zero_scope.v1"
        or scope["benchmark_sha256"] != digest(root / BENCHMARK)
        or scope["rubric_sha256"] != digest(root / RUBRIC)
        or scope["seeds"] != list(SEEDS)
        or benchmark["seeds"] != list(SEEDS)
        or scope["final_step"] != STEPS[-1]
        or tuple(scope["candidates"]) != ARMS
        or scope["baseline_pairs"] != [list(ARMS)]
        or scope["thresholds"] != PRIMARY_THRESHOLDS
        or scope["both_seeds_positive"] is not True
    ):
        raise ValueError("Step-zero REPA scope differs from the locked comparison")
    return scope, benchmark


def read_evidence(
    root: Path,
    scope: JsonDict,
) -> tuple[Path, JsonDict, Path, JsonDict]:
    """核对原 Uniform 30k 回执和新训练的配对验收。

    Args:
        root: 项目根目录。
        scope: 已确认的本轮比较范围。

    Raises:
        OSError/ValueError: 原基线被改动，或训练验收未覆盖完整 0 到 30k 配对。

    Results:
        tuple: 原 Uniform 回执路径及内容、新训练验收路径及内容。
    """
    baseline = scope["candidates"]["uniform"]
    uniform_path = root / baseline["receipt"]
    uniform = read_json(uniform_path)
    if (
        digest(uniform_path) != baseline["receipt_sha256"]
        or uniform["arm"] != ARM
        or uniform["status"] != "completed"
        or uniform["checkpoint_step"] != STEPS[-1]
        or len(uniform["records"]) != 256
    ):
        raise ValueError("The original Uniform benchmark receipt differs from its lock")
    path = root / scope["candidates"]["repa_zero"]["run"] / "acceptance.json"
    accepted = read_json(path)
    expected = {
        "schema": "minigen.anime_b2_p1_repa_zero.acceptance.v1",
        "status": "verified",
        "arm": ARM,
        "step": STEPS[-1],
        "training_updates": STEPS[-1],
        "baseline_sha256": uniform["checkpoint_sha256"],
        "baseline_run_id": uniform["run_id"],
        "data_identity": uniform["data_identity"],
        "matched_initialization": True,
        "paired_stream_and_rng": True,
    }
    snapshots = accepted["snapshots"]
    if (
        any(accepted.get(key) != value for key, value in expected.items())
        or accepted["run_id"] == uniform["run_id"]
        or tuple(row["step"] for row in snapshots) != STEPS
        or any(item["file"] != f"step_{item['step']:06d}.pt" for item in snapshots)
        or accepted["checkpoint"]
        != (path.parent / snapshots[-1]["file"]).relative_to(root).as_posix()
        or accepted["checkpoint_sha256"] != snapshots[-1]["sha256"]
    ):
        raise ValueError("Training acceptance does not establish matched 0–30k ancestry")
    return uniform_path, uniform, path, accepted


def frozen_inference(
    uniform: JsonDict,
) -> str:
    """核对当前 FP32 推理包和 Torch 与原 Uniform 一致。

    Args:
        uniform: 原 Uniform 生成回执。

    Raises:
        OSError/ValueError: 推理源码不可读或身份与原采样不同。

    Results:
        str: 冻结推理包的 SHA-256 摘要。
    """
    import torch

    from minigen.training.config import build_model

    package = Path(inspect.getfile(build_model)).resolve().parents[1]
    source_sha = hashlib.sha256()
    for file in sorted(package.rglob("*.py")):
        source_sha.update(str(file.relative_to(package)).encode() + b"\0" + file.read_bytes())
    actual = source_sha.hexdigest()
    if actual != uniform["source_sha256"] or str(torch.__version__) != uniform["evaluation_torch"]:
        raise ValueError("Use the same frozen six-model inference package and Torch as Uniform")
    return actual


def load_ema(
    evidence: Path,
    accepted: JsonDict,
    step: int,
    uniform: JsonDict,
) -> nn.Module:
    """读取已验收的 REPA 编号快照，仅加载 EMA 主干。

    Args:
        evidence: 验收文件路径，和编号快照在同一目录。
        accepted: 已核对的训练验收内容。
        step: 10k、20k 或 30k 的实际优化步数。
        uniform: 用于核对主干配置和数据身份的原回执。

    Raises:
        OSError/ValueError/RuntimeError: 快照、步数或主干规格不符。

    Results:
        nn.Module: CPU 上、关闭训练状态和梯度的 EMA 模型。
    """
    import torch

    from minigen.autoencoders.sdxl import hash_file
    from minigen.training.checkpoint import CHECKPOINT_SCHEMA, run_identity
    from minigen.training.config import build_model

    spec = next(row for row in accepted["snapshots"] if row["step"] == step)
    snapshot = evidence.parent / spec["file"]
    if hash_file(snapshot) != spec["sha256"]:
        raise ValueError(f"REPA checkpoint differs from accepted snapshot: {snapshot}")
    state = torch.load(snapshot, map_location="cpu", weights_only=True, mmap=True)
    contract = state["contract"]
    if (
        state["schema"] != CHECKPOINT_SCHEMA
        or state["objective"] != "flow_velocity"
        or state["step"] != step
        or state["scheduler"]["step"] != step
        or run_identity(contract) != accepted["run_id"]
        or contract["source_sha256"] != accepted["source_sha256"]
        or state["config"]["model"] != uniform["model_config"]
        or state["data_identity"] != uniform["data_identity"]
    ):
        raise ValueError(f"REPA checkpoint contract is inconsistent: {snapshot}")
    with torch.device("meta"):
        model = build_model(uniform["model_config"])
    model.load_state_dict(state["ema"], strict=True, assign=True)
    if (
        sum(parameter.numel() for parameter in model.parameters())
        != uniform["trainable_parameters"]
    ):
        raise ValueError("The EMA backbone size differs from Uniform")
    return model.eval().requires_grad_(False)


def verify_pngs(
    folder: Path,
    receipt: JsonDict,
) -> None:
    """重新核对一组生成产物的全部 PNG 完整字节摘要。

    Args:
        folder: 该组生成目录。
        receipt: 固定题目、初噪和 PNG 哈希登记。

    Raises:
        OSError/ValueError: 文件缺失、路径不合法或内容变动。
    """
    for row in receipt["records"]:
        name = row["image_path"]
        if Path(name).name != name or not name.endswith(".png"):
            raise ValueError(f"Invalid generated image path: {name}")
        if digest(folder / name) != row["image_sha256"]:
            raise ValueError(f"Generated image hash changed: {folder / name}")


def reuse_uniform(
    source: Path,
    target: Path,
    receipt: JsonDict,
) -> None:
    """按原登记逐图复用已经验收的 Uniform 输出。

    Args:
        source: 原图目录。
        target: 本轮隔离的目标目录。
        receipt: 原回执加上本次配对来源登记。

    Raises:
        OSError/ValueError: 图片、已发布回执或输入摘要不相符。

    副作用:
        原子发布二次引用的图片副本和回执，保留已有的正确结果。
    """
    if target.exists():
        if read_json(target / "receipt.json") != receipt:
            raise ValueError(f"Existing Uniform output has another scope: {target}")
        verify_pngs(target, receipt)
        return
    verify_pngs(source, receipt)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".uniform-", dir=target.parent) as temporary:
        pending = Path(temporary) / target.name
        pending.mkdir()
        for item in receipt["records"]:
            name = item["image_path"]
            shutil.copyfile(source / name, pending / name)
        write_new_json(pending / "receipt.json", receipt)
        pending.rename(target)


def paired_formal(
    root: Path,
    output: Path,
) -> tuple[JsonDict, JsonDict, JsonDict, str]:
    """核对两份正式生成回执、逐端点配对及全部 512 张 PNG。

    Args:
        root: 冻结协议、原 Uniform 及新训练验收所在项目根。
        output: 本轮独立输出根目录。

    Raises:
        OSError/ValueError: 图片、端点、模型、缓存、源码或采样条件不成对。

    Results:
        tuple: 可交给共享盲评渲染器的范围、题库、生成回执及范围摘要。
    """
    scope, benchmark = read_scope(root)
    scope_hash = digest(root / SCOPE)
    original, uniform, acceptance, accepted = read_evidence(root, scope)
    receipts = {arm: read_json(output / "generation" / arm / "receipt.json") for arm in ARMS}
    baseline, candidate = (receipts[arm] for arm in ARMS)
    reused = uniform | {
        "arm": "uniform",
        "original_receipt_sha256": digest(original),
        "comparison_scope_sha256": scope_hash,
    }
    expected = {
        "arm": "repa_zero",
        "status": "completed",
        "checkpoint_step": STEPS[-1],
        "checkpoint_sha256": accepted["checkpoint_sha256"],
        "run_id": accepted["run_id"],
        "source_sha256": accepted["source_sha256"],
        "inference_source_sha256": uniform["source_sha256"],
        "comparison_scope_sha256": scope_hash,
        "training_acceptance_sha256": digest(acceptance),
    }
    shared = (*SHARED, "model_config", "trainable_parameters", "weights")
    if (
        baseline != reused
        or any(candidate.get(key) != value for key, value in expected.items())
        or any(candidate[key] != uniform[key] for key in shared)
        or [tuple(row[key] for key in RECORD_FIELDS) for row in candidate["records"]]
        != [tuple(row[key] for key in RECORD_FIELDS) for row in uniform["records"]]
        or uniform["sampling"] != benchmark["sampling"]
    ):
        raise ValueError("Formal outputs disagree on the frozen Uniform/REPA identities")
    for arm, receipt in receipts.items():
        verify_pngs(output / "generation" / arm, receipt)
    return scope, benchmark, receipts, scope_hash


def generate(
    root: Path,
    output: Path,
) -> None:
    """复用 Uniform 原图并为完成训练的 REPA EMA 生成原题全量端点。

    Args:
        root: 含已冻结组件、已验收训练及原生成产物的项目目录。
        output: 本轮独立输出根目录。

    Raises:
        OSError/ValueError/RuntimeError: 无法配对原协议、缓存、快照、初噪或设备。

    副作用:
        设置 CUDA 推理精度，原子发布两组 PNG 与生成回执，优化器更新为 0。
    """
    import torch
    from evaluate_anime_time_ablation import tensor_digest
    from generate_anime_benchmark import (
        benchmark_noise,
        encode_benchmark_conditions,
        plan_endpoints,
        publish_benchmark_arm,
        read_protocol,
        validate_sources,
    )
    from run_anime_b1 import open_anime_cache
    from train_anime_six import read_arm_config

    from minigen.autoencoders.sdxl import FrozenVAE, hash_file
    from minigen.training.runtime import resolve_device

    started = perf_counter()
    scope, _ = read_scope(root)
    original, uniform, evidence, accepted = read_evidence(root, scope)
    scope_hash = digest(root / SCOPE)
    target = output / "generation/repa_zero"
    reuse_uniform(
        original.parent,
        output / "generation/uniform",
        uniform
        | {
            "arm": "uniform",
            "original_receipt_sha256": digest(original),
            "comparison_scope_sha256": scope_hash,
        },
    )
    if target.exists():
        paired_formal(root, output)
        return

    inference_sha = frozen_inference(uniform)
    if hash_file(root / "scripts/generate_anime_benchmark.py") != uniform["sampler_helper_sha256"]:
        raise ValueError("The current sampling helper is different from Uniform")
    benchmark, exclusions, protocol = read_protocol(root)
    config, data = read_arm_config(root, ARM)
    source, _, blank, identity = open_anime_cache(root, data)
    validate_sources(benchmark, exclusions, source, identity)
    endpoints = plan_endpoints(benchmark)
    device = resolve_device("cuda", "fp32")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    with torch.inference_mode():
        condition = encode_benchmark_conditions(root, root / data["clip_lock"], endpoints)
        features_hash, mask_hash = tensor_digest(condition.features), tensor_digest(condition.mask)
        if (
            config.model != uniform["model_config"]
            or identity != uniform["data_identity"]
            or features_hash != uniform["condition_features_sha256"]
            or mask_hash != uniform["condition_mask_sha256"]
            or any(
                tensor_digest(benchmark_noise(seed)) != uniform["seed_noise_sha256"][str(seed)]
                for seed in SEEDS
            )
        ):
            raise ValueError("Conditioning, initial noise or the actual cache differs from Uniform")
        model = load_ema(evidence, accepted, STEPS[-1], uniform).to(device)
        vae = FrozenVAE.load(root, root / data["vae_lock"], device=str(device))
        publish_benchmark_arm(
            target,
            model,
            vae,
            condition.to(device),
            blank.to(device),
            endpoints,
            benchmark["sampling"],
            protocol
            | {
                "arm": "repa_zero",
                "checkpoint_step": STEPS[-1],
                "checkpoint_path": accepted["checkpoint"],
                "checkpoint_sha256": accepted["checkpoint_sha256"],
                "run_id": accepted["run_id"],
                "source_sha256": accepted["source_sha256"],
                "inference_source_sha256": inference_sha,
                "data_identity": identity,
                "model_config": config.model,
                "trainable_parameters": uniform["trainable_parameters"],
                "weights": "ema",
                "comparison_scope_sha256": scope_hash,
                "training_acceptance_sha256": digest(evidence),
                "condition_features_sha256": features_hash,
                "condition_mask_sha256": mask_hash,
                "sampler_helper_sha256": uniform["sampler_helper_sha256"],
                "sampler_sha256": digest(Path(__file__)),
            },
            started,
        )
    paired_formal(root, output)


def uniform_dev(
    root: Path,
    scope: JsonDict,
    uniform: JsonDict,
) -> tuple[Path, dict[int, JsonDict]]:
    """读取三个历史开发样本回执并核对它们来自原 Uniform。

    Args:
        root: 项目根目录。
        scope: 本轮范围及冻结的原开发样本清单摘要。
        uniform: 原正式 Uniform 30k 回执。

    Raises:
        OSError/ValueError: 原开发范围、生成回执或配对信息不符。

    Results:
        tuple: 原 generation 根目录和按里程碑步数索引的三个回执。
    """
    manifest_path = root / scope["uniform_milestone_manifest"]
    if (
        digest(manifest_path) != scope["uniform_milestone_manifest_sha256"]
        or digest(root / UNIFORM_DEV_SCOPE) != scope["uniform_milestone_scope_sha256"]
    ):
        raise ValueError("Original Uniform development manifest or scope changed")
    original = read_json(root / UNIFORM_DEV_SCOPE)
    files = read_json(manifest_path)["files"]
    if original["run_id"] != uniform["run_id"]:
        raise ValueError("Original development and formal Uniform refer to different runs")
    receipts = {}
    for step in STEPS:
        source = manifest_path.parent / "generation" / f"step_{step:06d}" / "receipt.json"
        receipt = read_json(source)
        expected = {
            "schema": "minigen.anime_b2_milestones.generation.v1",
            "status": "completed",
            "run_id": uniform["run_id"],
            "model_config": uniform["model_config"],
            "source_sha256": uniform["source_sha256"],
            "data_identity": uniform["data_identity"],
            "checkpoint_step": step,
            "checkpoint_sha256": original["checkpoints"][str(step)]["sha256"],
            "seed": 5001,
            "guidance": 3,
            "method": "euler",
            "steps": 40,
            "precision": "fp32",
            "sampling_batch_size": 4,
            "weights": "ema",
            "torch_version": uniform["evaluation_torch"],
        }
        if (
            digest(source) != files[source.relative_to(manifest_path.parent).as_posix()]
            or any(receipt.get(key) != value for key, value in expected.items())
            or [row["index"] for row in receipt["records"]] != list(range(16))
            or any(
                row["image_sha256"]
                != files[
                    (source.parent / row["image_path"]).relative_to(manifest_path.parent).as_posix()
                ]
                for row in receipt["records"]
            )
        ):
            raise ValueError(f"The original Uniform development receipt changed: {step}")
        receipts[step] = receipt
    return manifest_path.parent / "generation", receipts


def candidate_dev_fields(
    accepted: JsonDict,
    evidence_hash: str,
    uniform: JsonDict,
    step: int,
) -> JsonDict:
    """绑定里程碑 PNG 回执所需的检查点及推理身份。

    Args:
        accepted: 本轮完整训练的验收数据。
        evidence_hash: 验收文件摘要。
        uniform: 同一步的原 Uniform 回执。
        step: 本次查看的实际优化更新数。

    Results:
        JsonDict: 每步采样必须匹配的来源及固定配置。
    """
    fields = (
        "model_config",
        "data_identity",
        "seed",
        "guidance",
        "method",
        "steps",
        "precision",
        "sampling_batch_size",
        "weights",
        "torch_version",
    )
    return {key: uniform[key] for key in fields} | {
        "schema": "minigen.anime_b2_p1_repa_zero.dev_generation.v1",
        "status": "completed",
        "arm": "repa_zero",
        "run_id": accepted["run_id"],
        "source_sha256": accepted["source_sha256"],
        "inference_source_sha256": uniform["source_sha256"],
        "checkpoint_step": step,
        "checkpoint_sha256": next(
            row["sha256"] for row in accepted["snapshots"] if row["step"] == step
        ),
        "training_acceptance_sha256": evidence_hash,
    }


def verify_dev(
    root: Path,
    output: Path,
) -> dict[int, JsonDict]:
    """回读三个里程碑的 96 张正式保存图及其同噪配对证据。

    Args:
        root: 实验范围及验收所在项目根。
        output: 本轮整个输出目录。

    Raises:
        OSError/ValueError: 开发 PNG、权重或同题初噪不一致。

    Results:
        dict[int, JsonDict]: 三步已核验的候选回执，供 HTML 按题显示。
    """
    scope, _ = read_scope(root)
    _, uniform, evidence, accepted = read_evidence(root, scope)
    _, originals = uniform_dev(root, scope, uniform)
    receipts = {}
    for step, original in originals.items():
        folder = f"step_{step:06d}"
        baseline_dir = output / "milestones/uniform" / folder
        candidate_dir = output / "milestones/repa_zero" / folder
        baseline = read_json(baseline_dir / "receipt.json")
        candidate = read_json(candidate_dir / "receipt.json")
        expected = candidate_dev_fields(accepted, digest(evidence), original, step)
        pairs = [tuple(row[key] for key in DEV_RECORD_FIELDS) for row in original["records"]]
        if (
            original != baseline
            or any(candidate.get(key) != value for key, value in expected.items())
            or [tuple(row[key] for key in DEV_RECORD_FIELDS) for row in candidate["records"]]
            != pairs
        ):
            raise ValueError(
                f"The saved development images do not match the paired protocol: {step}"
            )
        verify_pngs(baseline_dir, baseline)
        verify_pngs(candidate_dir, candidate)
        receipts[step] = candidate
    return receipts


def dev_page(
    output: Path,
    receipts: dict[int, JsonDict],
) -> None:
    """在开发样本目录生成三步双列对照页。

    Args:
        output: 本轮输出根目录，内部已有已核验的 milestones 图像。
        receipts: 已核对身份和初噪的三步候选回执。

    副作用:
        写入开发样本 HTML 总览。
    """
    pieces = [
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        "<title>B2 开发样本 · 10k / 20k / 30k</title>",
        "<style>body{font:16px/1.6 system-ui;color:#17323c;background:#f5f3ed;max-width:1050px;",
        "margin:24px auto;padding:0 14px}article{background:#fff;padding:6px 14px;margin:12px 0}",
        ".pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}",
        "figure{margin:6px 0}img{width:100%;max-width:256px}</style>",
        "<h1>B2 同噪开发样本</h1><p>固定 16 条标签 · seed 5001 · EMA FP32 · Euler 40 · CFG 3</p>",
        "<nav>"
        + " · ".join(f'<a href="#step-{step}">{step // 1000}k</a>' for step in STEPS)
        + "</nav>",
    ]
    for step, receipt in receipts.items():
        pieces.append(f'<section id="step-{step}"><h2>{step // 1000}k</h2>')
        for row in receipt["records"]:
            label = escape(row["caption"])
            name = escape(row["image_path"], quote=True)
            pieces.append(f'<article><h3>{row["index"] + 1:02d} · {label}</h3><div class="pair">')
            for arm, display in (("uniform", "Uniform"), ("repa_zero", "第 0 步加入 REPA")):
                pieces.append(
                    f'<figure><figcaption>{display}</figcaption><img loading="lazy" '
                    f'alt="{display}" src="{arm}/step_{step:06d}/{name}"></figure>'
                )
            pieces.append("</div></article>")
        pieces.append("</section>")
    (output / "milestones/index.html").write_text("\n".join(pieces) + "\n</html>\n")


def milestones(
    root: Path,
    output: Path,
) -> None:
    """在训练验收后生成三步共 48 张 REPA 开发图，复用原 48 张 Uniform 图。

    Args:
        root: 含已验收检查点、缓存及冻结组件的项目根。
        output: 本轮独立输出根目录。

    Raises:
        OSError/ValueError/RuntimeError: 原图、初噪、题目、评测资产或推理失败。

    副作用:
        加载冻结模型，保存配对 PNG、回执和离线对照页，优化器更新为 0。
    """
    import torch
    from evaluate_anime_time_ablation import tensor_digest
    from run_anime_b1 import open_anime_cache
    from torchvision.utils import save_image
    from train_anime_six import read_arm_config

    from minigen.autoencoders.sdxl import FrozenVAE, hash_file
    from minigen.commands import selected_indices
    from minigen.contracts import Condition
    from minigen.samplers.flow import integrate
    from minigen.training.runtime import resolve_device

    scope, _ = read_scope(root)
    _, uniform, evidence, accepted = read_evidence(root, scope)
    origin, originals = uniform_dev(root, scope, uniform)
    for step, receipt in originals.items():
        name = f"step_{step:06d}"
        reuse_uniform(origin / name, output / "milestones/uniform" / name, receipt)
    if all((output / "milestones/repa_zero" / f"step_{step:06d}").exists() for step in STEPS):
        dev_page(output, verify_dev(root, output))
        return

    frozen_inference(uniform)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    device = resolve_device("cuda", "fp32")
    _, data = read_arm_config(root, ARM)
    source, cache, blank, identity = open_anime_cache(root, data)
    indices = selected_indices(source, data, "validation")[:16]
    noise = torch.randn((16, 4, 32, 32), generator=torch.Generator().manual_seed(5001))
    labels = [
        {
            "index": index,
            "sample_id": source.records["validation"][item]["sample_id"],
            "caption": source.records["validation"][item]["caption"],
            "noise_sha256": tensor_digest(noise[index : index + 1]),
            "image_path": f"sample_{index:02d}.png",
        }
        for index, item in enumerate(indices)
    ]
    if identity != uniform["data_identity"] or any(
        [{key: row[key] for key in DEV_RECORD_FIELDS} for row in receipt["records"]] != labels
        for receipt in originals.values()
    ):
        raise ValueError("Development cache, tags or initial noise differ from Uniform")
    entries = [cache.split("validation")[index] for index in indices]
    with torch.inference_mode():
        condition = Condition(
            torch.stack([row.text for row in entries]).float(),
            torch.stack([row.mask for row in entries]),
        ).to(device)
        blank = blank.to(device)
        vae = FrozenVAE.load(root, root / data["vae_lock"], device=str(device))
        for step, original in originals.items():
            target = output / "milestones/repa_zero" / f"step_{step:06d}"
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            model = load_ema(evidence, accepted, step, uniform).to(device)
            with TemporaryDirectory(prefix=".milestone-", dir=target.parent) as temporary:
                pending = Path(temporary) / target.name
                pending.mkdir()
                rows = []
                for start in range(0, len(labels), 4):
                    stop = start + 4
                    text = Condition(condition.features[start:stop], condition.mask[start:stop])
                    result = integrate(
                        model, noise[start:stop].to(device), text, blank, 40, 3.0, "euler"
                    )
                    images = vae.decode(result.samples).cpu()
                    if images.shape != (4, 3, 256, 256) or not torch.isfinite(images).all():
                        raise ValueError(f"Invalid milestone frames: {step}")
                    for image, row in zip(
                        (images.clamp(-1, 1) + 1) / 2, labels[start:stop], strict=True
                    ):
                        path = pending / row["image_path"]
                        save_image(image, path)
                        rows.append(row | {"image_sha256": hash_file(path)})
                write_new_json(
                    pending / "receipt.json",
                    candidate_dev_fields(accepted, digest(evidence), original, step)
                    | {"records": rows, "training_updates": 0},
                )
                pending.rename(target)
            del model
            print(
                f"Development step {step}: 16 new REPA images and 16 verified Uniform images",
                flush=True,
            )
    dev_page(output, verify_dev(root, output))


def verify_public(
    root: Path,
    output: Path,
) -> JsonDict:
    """验证回传的 208 张匿名题卡和公开评审文件，不读取私有映射。

    Args:
        root: 含冻结范围的项目根。
        output: 本轮回传的评测根目录。

    Raises:
        OSError/ValueError: 文件缺失、卡片数量、哈希或范围身份不一致。

    Results:
        JsonDict: 公开题卡和导出清单的验证回执。
    """
    read_scope(root)
    deck_path = output / "review/deck.json"
    manifest_path = output / "review/export_manifest.json"
    deck, manifest = read_json(deck_path), read_json(manifest_path)
    cards = {card["id"] for card in deck["items"]}
    public = {"review/blind_review.html", "review/deck.json", "review/score_template.json"}
    public.update(f"review/cards/{card}.png" for card in cards)
    if (
        len(cards) != 208
        or len(deck["items"]) != 208
        or deck["columns"] != ["alpha", "beta"]
        or manifest["review_id"] != deck["review_id"]
        or manifest["card_count"] != 208
        or manifest["image_count"] != 512
        or deck["comparison_scope_sha256"] != digest(root / SCOPE)
        or set(manifest["files"]) != public | {"private/key.json"}
        or manifest["files"]["private/key.json"] != deck["mapping_sha256"]
        or any(digest(output / name) != manifest["files"][name] for name in public)
    ):
        raise ValueError("The public blind deck or reference hashes differ from its export")
    return {
        "review_id": deck["review_id"],
        "anonymous_cards": 208,
        "deck_sha256": digest(deck_path),
    }


def verify_final(
    root: Path,
    output: Path,
) -> JsonDict:
    """验收已锁分、解盲、完成报告的 208 题及三个开发里程碑。

    Args:
        root: 项目根目录。
        output: 本轮评测和开发样本目录。

    Raises:
        OSError/ValueError: 盲评、开发图、锁分报告或全部配对产物尚不完整。

    Results:
        JsonDict: 可留存的评测完成状态、摘要、数量及主指标门槛结果。
    """
    public = verify_public(root, output)
    paired_formal(root, output)
    verify_dev(root, output)
    _, _, key, lock = locked_inputs(root, output, scope_path=SCOPE)
    metrics_path = output / "review/deblinded_metrics.json"
    metrics = read_json(metrics_path)
    expected = {f"{row['question_id']}_{row['seed']}.png" for row in key["assignments"].values()}
    if (
        metrics["locked_review"] != lock
        or metrics["checkpoint_identities"] != key["checkpoint_identities"]
        or len(expected) != 208
        or {path.name for path in (output / "comparisons").glob("*.png")} != expected
        or not (output / "index.html").stat().st_size
        or not (output / "milestones/index.html").stat().st_size
    ):
        raise ValueError("Evaluation did not finish the locked comparisons and both reports")
    paired = metrics["comparisons"]["uniform__repa_zero"]["metrics"]
    return public | {
        "schema": "minigen.anime_b2_p1_repa_zero.evaluation_verified.v1",
        "status": "verified",
        "formal_images": 512,
        "development_images": 96,
        "score_lock_sha256": digest(output / "review/scores.lock.json"),
        "metrics_sha256": digest(metrics_path),
        "gates": {metric: paired[metric]["passes"] for metric in PRIMARY_THRESHOLDS},
    }


def main() -> None:
    """运行指定的开发采样、正式采样、盲评或验收阶段。

    副作用:
        按选择写入评测文件或打印验证状态，优化器更新为 0。
    """
    actions = (
        "milestones",
        "generate",
        "render",
        "verify-public",
        "freeze",
        "reveal",
        "report",
        "verify-final",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=actions)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--scores", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    output = root / args.output
    if args.action == "milestones":
        milestones(root, output)
    elif args.action == "generate":
        generate(root, output)
    elif args.action == "render":
        prepared = paired_formal(root, output)
        if not (output / "review/export_manifest.json").exists():
            render(root, output, prepared=prepared)
        verify_public(root, output)
    elif args.action == "verify-public":
        print(json.dumps(verify_public(root, output), ensure_ascii=False, indent=2))
    elif args.action == "freeze":
        if args.scores is None:
            parser.error("freeze requires --scores")
        verify_public(root, output)
        freeze(output, root / args.scores)
    elif args.action == "reveal":
        paired_formal(root, output)
        reveal(root, output, scope_path=SCOPE)
    elif args.action == "report":
        paired_formal(root, output)
        report(root, output, scope_path=SCOPE)
    else:
        print(json.dumps(verify_final(root, output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
