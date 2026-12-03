# ruff: noqa: F722

"""在相同头像和局部扰动上对比冻结 CLIP 与 DINOv2 的空间特征。"""

import argparse
import json
import time
from collections.abc import Sequence
from hashlib import sha256
from math import copysign
from pathlib import Path

import cv2
import numpy as np
import torch
from cache_anime_repa_teacher import PROBE_CONFIG, FrozenPatchTeacher
from jaxtyping import Float, UInt8
from PIL import Image
from probe_anime_repa_teacher import elliptical_distance
from torch import Tensor, nn
from torch.nn import functional as F

from minigen._typing import JsonDict
from minigen.autoencoders.sdxl import hash_file

CONFIG_ROOT = Path("configs/evaluation")
LEGACY_IRIS = CONFIG_ROOT / "anime_repa_teacher_probe_v2_legacy_iris.json"
CONFIRMATION = CONFIG_ROOT / "anime_repa_teacher_probe_v2_cohort.json"
GRID = 24
RESOLUTION = 336
REGIONS = ("eye", "iris", "nose_mouth")
LAYERS = {"clip": (12, 18, 24), "dinov2": (6, 9, 12)}
DEFAULT_OUTPUT = Path("artifacts/exports/anime-faces-b1/repa_teacher_probe_v2")
DINO_REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"
DINO_WEIGHTS = Path("artifacts/models/eval/dinov2") / DINO_REVISION
DINO_HASHES = {
    "config.json": "f7ff4cfa73d2f70647dbf6950541ad25d73082d54c2e7e9bded160c7656b2a70",
    "model.safetensors": "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841",
    "preprocessor_config.json": "14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828",
}


def read_json(
    path: Path,
) -> JsonDict:
    """读取探针配置或模型的 JSON 元数据。

    Args:
        path: 本地 JSON 文件路径。

    Raises:
        OSError/ValueError: 文件不可读或 JSON 无效。

    Results:
        JsonDict: 已解析的配置对象。
    """
    return json.loads(path.read_text())


def cohort_items(
    config: JsonDict,
    cohort: str,
) -> tuple[list[JsonDict], Path]:
    """取得已冻结的头像列表和对应的附加标注文件。

    Args:
        config: 原探针配置，包含旧 32 张的图像身份和眼／鼻口区域。
        cohort: legacy 或 confirmation。

    Raises:
        KeyError/OSError: 冻结样本标注不全或文件不可读。

    Results:
        tuple: 带三类区域标注的样本列表，以及本轮补充标注的路径。
    """
    if cohort == "confirmation":
        return read_json(CONFIRMATION)["items"], CONFIRMATION
    iris = {
        row["sample_id"]: {"center": row["center"], "radius": row["radius"]}
        for row in read_json(LEGACY_IRIS)["items"]
    }
    return [
        {**item, "regions": {**item["regions"], "iris": iris[item["sample_id"]]}}
        for item in config["items"]
    ], LEGACY_IRIS


def validate_cohort(
    config: JsonDict,
    items: Sequence[JsonDict],
    confirmation: bool,
) -> None:
    """核对验证划分、近重复组隔离和每张原图的哈希。

    Args:
        config: 原探针配置，提供冻结数据和题库的完整身份。
        items: 要检查的 32 张固定头像。
        confirmation: 是否启用对原探针组的额外排除。

    Raises:
        OSError/ValueError/KeyError: 路径或冻结身份不匹配，或分组重叠。
    """
    for identity in ("manifest", "benchmark", "benchmark_exclusions"):
        if hash_file(Path(config[identity])) != config[f"{identity}_sha256"]:
            raise ValueError(f"Changed probe dependency: {identity}")
    benchmark = read_json(Path(config["benchmark"]))
    exclusions = read_json(Path(config["benchmark_exclusions"]))
    excluded = {row["source"]["group_id"] for row in benchmark["regular"] + benchmark["pairs"]}
    excluded.update(group for item in exclusions["groups"].values() for group in item["group_ids"])
    if confirmation:
        excluded.update(item["group_id"] for item in config["items"])
    groups = {item["group_id"] for item in items}
    if len(items) != 32 or len(groups) != 32 or groups & excluded:
        raise ValueError("Expected 32 distinct eligible validation groups")
    lookup = {item["sample_id"] for item in items}
    with Path(config["manifest"]).open() as source:
        data = {
            row["sample_id"]: row
            for line in source
            if (row := json.loads(line))["sample_id"] in lookup
        }
    for item in items:
        row = data[item["sample_id"]]
        path = Path(config["image_root"]) / item["image_path"]
        if (
            row["split"] != "validation"
            or any(row[key] != item[key] for key in ("group_id", "image_path", "sha256"))
            or hash_file(path) != item["sha256"]
        ):
            raise ValueError(f"Changed validation sample: {path}")


def build_variants(
    pixels: UInt8[np.ndarray, " h w c"],
    region: JsonDict,
    reshape_iris: bool,
) -> tuple[list[Image.Image], float]:
    """构造几何、轻微重采样和等区域像素变化色偏三个变体。

    Args:
        pixels: 256×256 RGB 原图。
        region: 椭圆中心、半径和非虹膜区域的峰值位移，单位为输入像素。
        reshape_iris: 是否在固定中心围绕虹膜作垂直压缩。

    Raises:
        ValueError: 扰动无像素变化或色偏无法实现预定匹配。

    Results:
        tuple: 顺序固定的三张变体，以及色偏／几何的局部 RGB L1 比。
    """
    center, radius = region["center"], region["radius"]
    distance = elliptical_distance(256, center, radius)
    mask = np.clip(1 - distance / 4, 0, 1) ** 2
    y, x = np.indices(distance.shape, dtype=np.float32)
    if reshape_iris:
        # 逆向映射以虹膜中心为轴，边缘平滑过渡到未扰动的原图。
        dx, dy = 0, 0.85 * (y - center[1])
        sham_x, sham_y = 0, 0.5
    else:
        dx, dy = region["offset"]
        sham_x, sham_y = copysign(0.5, dx), copysign(0.5, dy)
    geometry = cv2.remap(pixels, x + dx * mask, y + dy * mask, cv2.INTER_LINEAR)
    sham = cv2.remap(pixels, x + sham_x * mask, y + sham_y * mask, cv2.INTER_LINEAR)
    rgb = pixels.astype(np.float32)
    weights = mask[..., None]
    delta = (np.array([40, 210, 70], dtype=np.float32) - rgb) * weights
    geometric_energy = float(np.mean(np.abs(geometry - rgb) * weights))
    if geometric_energy == 0:
        raise ValueError("Geometry made no change in the annotated region")
    strength = geometric_energy / float(np.mean(np.abs(delta) * weights))
    low, high = 0.0, max(1.0, 2 * strength)
    # 用实际量化后的 RGB 差匹配，避免小虹膜区域的舍入改变色偏强度。
    for _ in range(16):
        color = np.clip(np.rint(rgb + strength * delta), 0, 255).astype(np.uint8)
        ratio = float(np.mean(np.abs(color - rgb) * weights)) / geometric_energy
        if 0.9 <= ratio <= 1.1:
            return [Image.fromarray(value) for value in (geometry, sham, color)], ratio
        if ratio < 0.9:
            low = strength
        else:
            high = strength
        strength = (low + high) / 2
    raise ValueError("Colour perturbation could not match geometric RGB L1 within 10%")


def make_inputs(
    config: JsonDict,
    item: JsonDict,
) -> tuple[list[Image.Image], dict[str, float]]:
    """读取一张固定头像并生成两位教师共用的十张输入。

    Args:
        config: 提供图像根路径的探针配置。
        item: 带冻结身份和三个区域标注的头像条目。

    Raises:
        OSError/ValueError: 原图不可读，或扰动和色偏无法配对。

    Results:
        tuple: 原图和眼位、虹膜、鼻口各三张变体，以及各区域色偏匹配比。
    """
    path = Path(config["image_root"]) / item["image_path"]
    with Image.open(path) as source:
        original = source.convert("RGB")
    inputs = [original]
    ratios = {}
    for name in REGIONS:
        variants, ratios[name] = build_variants(
            np.asarray(original), item["regions"][name], name == "iris"
        )
        inputs.extend(variants)
    return inputs, ratios


def load_teacher(
    name: str,
    device: torch.device,
    dino_path: Path,
) -> tuple[nn.Module, Float[Tensor, "1 3 1 1"], Float[Tensor, "1 3 1 1"], str]:
    """离线加载一位教师和该权重对应的 RGB 归一化参数。

    Args:
        name: clip 或 dinov2。
        device: 冻结 FP32 前向设备。
        dino_path: 固定 DINOv2 模型和预处理文件所在目录。

    Raises:
        OSError/ValueError/RuntimeError: 资产读取、权重身份或模型初始化失败。

    Results:
        tuple: 冻结模型、RGB 均值与标准差、权重 SHA-256。
    """
    if name == "clip":
        lock = read_json(Path("configs/models/evaluation.json"))["models"]["clip"]
        teacher = FrozenPatchTeacher(Path.cwd(), device)
        return (
            teacher.model,
            teacher.mean,
            teacher.std,
            lock["files"]["pytorch_model.bin"]["sha256"],
        )

    from transformers import Dinov2Model

    for filename, expected_hash in DINO_HASHES.items():
        if hash_file(dino_path / filename) != expected_hash:
            raise ValueError(f"Unexpected DINOv2 asset: {filename}")
    model = Dinov2Model.from_pretrained(dino_path, local_files_only=True, use_safetensors=True)
    normalization = read_json(dino_path / "preprocessor_config.json")
    mean = torch.tensor(normalization["image_mean"], device=device)[None, :, None, None]
    std = torch.tensor(normalization["image_std"], device=device)[None, :, None, None]
    return (
        model.eval().requires_grad_(False).float().to(device),
        mean,
        std,
        DINO_HASHES["model.safetensors"],
    )


@torch.inference_mode()
def extract_layers(
    model: nn.Module,
    images: Sequence[Image.Image],
    mean: Float[Tensor, "1 3 1 1"],
    std: Float[Tensor, "1 3 1 1"],
    layers: Sequence[int],
    batch_size: int,
) -> dict[int, Float[Tensor, "b h w d"]]:
    """单次前向同时取出多个 block 的未投影空间特征。

    Args:
        model: 已冻结、运行在目标设备的视觉 Transformer。
        images: 同一正方形输入网格上定义的 RGB 原图与变体。
        mean: 教师的 RGB 归一化均值。
        std: 教师的 RGB 归一化标准差。
        layers: 从一开始计数的 Transformer block 号。
        batch_size: 一次前向的最大变体数。

    Raises:
        ValueError/RuntimeError: patch 网格、数值或模型前向失败。

    Results:
        dict: 层号到 CPU FP32 特征的映射，h、w 都是 24，末维已 L2 归一化。
    """
    result = {layer: [] for layer in layers}
    for start in range(0, len(images), batch_size):
        pixels = np.stack(
            [
                np.asarray(image.resize((RESOLUTION, RESOLUTION), Image.Resampling.BICUBIC))
                for image in images[start : start + batch_size]
            ]
        )
        batch = torch.from_numpy(pixels).to(mean.device, torch.float32).permute(0, 3, 1, 2)
        outputs = model(pixel_values=(batch.div_(255) - mean) / std, output_hidden_states=True)
        for layer in layers:
            spatial = outputs.hidden_states[layer][:, 1:]
            if spatial.shape[1] != GRID * GRID or not torch.isfinite(spatial).all().item():
                raise ValueError("Expected finite 24×24 patch features without CLS")
            grid = spatial.reshape(spatial.size(0), GRID, GRID, -1)
            result[layer].append(F.normalize(grid.float(), dim=-1).cpu())
    return {layer: torch.cat(grids) for layer, grids in result.items()}


def score_region(
    features: Float[Tensor, "b h w d"],
    region: JsonDict,
    color_ratio: float,
) -> dict[str, float]:
    """计算三个变体的局部响应、远端响应及其比值。

    Args:
        features: 原图、几何、重采样、色偏的单位范数 CPU 特征，空间网格为 24×24。
        region: 原图上的椭圆中心和半径。
        color_ratio: 色偏／几何的实际局部 RGB L1 比。

    Results:
        dict: 局部和远端 1−cosine 响应、几何比较比值、颜色匹配比。
    """
    center, radius = region["center"], region["radius"]
    values = (1 - (features[1:] * features[0]).sum(-1)).clamp_min(0).numpy()
    # 按面积覆盖加权，避免虹膜中心恰好落在几个网格交界时只计单一格。
    inner = (elliptical_distance(256, center, radius) <= 1.3**2).astype(np.float32)
    area = cv2.resize(inner, (GRID, GRID), interpolation=cv2.INTER_AREA)
    exterior = elliptical_distance(GRID, center, radius) >= 2.5**2
    geometry, resample, color = (values * area).sum(axis=(1, 2)) / area.sum()
    remote = values[0, exterior].mean()
    return {
        "geometry_roi": float(geometry),
        "resample_roi": float(resample),
        "photometric_roi": float(color),
        "geometry_exterior": float(remote),
        "geometry_vs_resample_ratio": float(geometry / max(resample, 1e-8)),
        "roi_vs_exterior_ratio": float(geometry / max(remote, 1e-8)),
        "geometry_vs_photometric_ratio": float(geometry / max(color, 1e-8)),
        "photometric_pixel_ratio": color_ratio,
    }


def main() -> None:
    """按教师和样本组运行冻结 FP32 编码并记录逐图响应。

    副作用:
        加载本地权重，执行冻结前向，落盘每组 32 张头像的模型响应和身份。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", required=True, choices=tuple(LAYERS))
    parser.add_argument("--cohort", required=True, choices=("legacy", "confirmation"))
    parser.add_argument("--dino-path", type=Path, default=DINO_WEIGHTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("batch size and thread count must be positive")
    started = time.monotonic()
    torch.set_num_threads(args.threads)
    config = read_json(PROBE_CONFIG)
    items, annotation = cohort_items(config, args.cohort)
    validate_cohort(config, items, confirmation=args.cohort == "confirmation")
    layers = LAYERS[args.teacher]
    print(f"Loading {args.teacher} for {args.cohort} on {args.device}", flush=True)
    model, mean, std, weight_hash = load_teacher(
        args.teacher, torch.device(args.device), args.dino_path
    )
    rows = []
    for index, item in enumerate(items, 1):
        images, ratios = make_inputs(config, item)
        features = extract_layers(model, images, mean, std, layers, args.batch_size)
        scores = {}
        for layer, grid in features.items():
            scores[layer] = {}
            for offset, region in enumerate(REGIONS):
                start = 1 + 3 * offset
                scores[layer][region] = score_region(
                    grid[[0, start, start + 1, start + 2]], item["regions"][region], ratios[region]
                )
        rows.append(
            {
                "sample_id": item["sample_id"],
                "group_id": item["group_id"],
                "input_sha256": item["sha256"],
                "stratum": item.get("stratum", "legacy"),
                "variants_sha256": [sha256(image.tobytes()).hexdigest() for image in images],
                "scores": scores,
            }
        )
        if index == 1 or index % 4 == 0:
            print(
                f"{args.teacher}/{args.cohort} {index}/32, {time.monotonic() - started:.1f}s",
                flush=True,
            )
    receipt = {
        "teacher": args.teacher,
        "weight_sha256": weight_hash,
        "layers": layers,
        "cohort": args.cohort,
        "annotation": str(annotation),
        "annotation_sha256": hash_file(annotation),
        "probe_config_sha256": hash_file(PROBE_CONFIG),
        "device": args.device,
        "feature_dtype": "float32",
        "input_resolution": RESOLUTION,
        "feature_grid": GRID,
        "images": sum(len(row["variants_sha256"]) for row in rows),
        "optimizer_updates": 0,
        "elapsed_seconds": time.monotonic() - started,
        "rows": rows,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / f"{args.teacher}_{args.cohort}.json"
    destination.write_text(json.dumps(receipt, indent=2) + "\n")
    print(destination, flush=True)


if __name__ == "__main__":
    main()
