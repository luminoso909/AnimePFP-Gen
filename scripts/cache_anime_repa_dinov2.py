"""将冻结训练图像编码为 DINOv2 第十二层 REPA 教师缓存。"""

import argparse
import fcntl
import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from cache_anime_repa_teacher import (
    RAW_DIR,
    REVISION,
    ROOT,
    SOURCE,
    fetch_file,
    iter_pixels,
    source_assets,
    training_rows,
)
from probe_anime_repa_teachers_v2 import (
    DINO_HASHES,
    DINO_REVISION,
    DINO_WEIGHTS,
    GRID,
    extract_layers,
    load_teacher,
    read_json,
)

from minigen._typing import JsonDict
from minigen.autoencoders.sdxl import hash_file
from minigen.data.cache_writer import _sync_file, _write_json
from minigen.training.runtime import resolve_device

OUTPUT = Path("artifacts/cache/anime_faces_256/b2_p1_repa_dinov2_l12")
FEATURE_SPEC = "rgb256:bicubic336/dinov2-fp32:block12_raw:patch24x24:l2"
SCHEMA = "minigen.anime_repa_dinov2.v1"
MODEL = "facebook/dinov2-base"
DINO_SIZES = {
    "config.json": 548,
    "model.safetensors": 346_345_912,
    "preprocessor_config.json": 436,
}
LAYER = 12
WIDTH = 768
COMMIT_ROWS = 256


def prepare_assets(
    root: Path,
    base_url: str,
) -> None:
    """在缓存目标机下载并核对固定版本头像分片和教师文件。

    Args:
        root: 存放既有头像资产及将要生成的缓存的项目根路径。
        base_url: Hugging Face 官方 HTTPS 站点或其公开镜像。

    Raises:
        ValueError/OSError/CalledProcessError: 公开文件身份、下载或校验失败。

    副作用:
        下载缺失的 Parquet 分片或冻结模型文件，通过校验后发布。
    """
    jobs = [
        (
            f"{base_url}/datasets/{SOURCE}/resolve/{REVISION}/{name}",
            root / RAW_DIR / name,
            size,
            digest,
        )
        for name, (size, digest) in source_assets().items()
    ]
    jobs.extend(
        (
            f"{base_url}/{MODEL}/resolve/{DINO_REVISION}/{name}",
            root / DINO_WEIGHTS / name,
            DINO_SIZES[name],
            digest,
        )
        for name, digest in DINO_HASHES.items()
    )
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = [executor.submit(fetch_file, *job) for job in jobs]
        for future in futures:
            future.result()


def cache_identity(
    sample_ids: list[str],
    manifest_sha256: str,
) -> JsonDict:
    """构造写入和读取教师数组共用的冻结身份。

    Args:
        sample_ids: 已核验的有序头像训练样本 ID。
        manifest_sha256: 同一表示缓存的完整源清单摘要。

    Results:
        JsonDict: 数据顺序、规格、教师版本、形状及 dtype。
    """
    return {
        "schema": SCHEMA,
        "feature_spec": FEATURE_SPEC,
        "shape": [len(sample_ids), GRID * GRID, WIDTH],
        "dtype": "float16",
        "train_ids_sha256": hashlib.sha256(json.dumps(sample_ids).encode()).hexdigest(),
        "source_manifest_sha256": manifest_sha256,
        "weights_sha256": DINO_HASHES["model.safetensors"],
        "model_revision": DINO_REVISION,
    }


def verify_cache(
    root: Path,
    sample_ids: list[str],
    manifest_sha256: str,
) -> tuple[np.memmap, JsonDict]:
    """验证发布的教师数组并返回只读映射与完整身份。

    Args:
        root: 已发布教师缓存和原头像数据的项目根路径。
        sample_ids: 训练表示缓存的有序头像 ID。
        manifest_sha256: 训练数据使用的冻结清单摘要。

    Raises:
        OSError/ValueError/KeyError: 文件不可读、身份、形状或摘要不符。

    Results:
        tuple: 只读 FP16 映射 [n_s,576,768] 及发布索引。
    """
    directory = root / OUTPUT
    path = directory / "train.npy"
    identity = read_json(directory / "index.json")
    expected = cache_identity(sample_ids, manifest_sha256)
    if any(identity.get(key) != value for key, value in expected.items()):
        raise ValueError("DINOv2 cache does not match the frozen training identity")
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if (
        tuple(expected["shape"]) != array.shape
        or array.dtype != np.float16
        or hash_file(path) != identity["array_sha256"]
    ):
        raise ValueError("DINOv2 cache array differs from its published index")
    return array, identity


def fill_stage(
    root: Path,
    stage: Path,
    rows: list[JsonDict],
    identity: JsonDict,
    device: torch.device,
    batch_size: int,
) -> JsonDict:
    """按已提交行号续写教师数组，并完成发布前的全量回读。

    Args:
        root: 固定原图和 DINOv2 教师模型所在的项目根路径。
        stage: 本轮独占的同级暂存目录。
        rows: 与训练表示行顺序一致的源 Parquet 行。
        identity: 教师、数据、形状和归一化的冻结身份。
        device: 运行已冻结的 FP32 视觉教师的设备。
        batch_size: 单次教师前向处理的图像张数。

    Raises:
        OSError/ValueError/RuntimeError: 资产、进度、数组或视觉前向不符合约定。

    Results:
        JsonDict: 全量通过校验的索引，包含最终数组摘要。

    副作用:
        读取冻结原像素、加载视觉模型、输出进度，增量写入数组并同步提交行号。
    """
    stage.mkdir(exist_ok=True)
    path = stage / "train.npy"
    journal = stage / ".progress.json"
    contract = {"identity": identity, "device": str(device)}
    if journal.exists():
        previous = read_json(journal)
        completed = previous["rows"]
        if previous["contract"] != contract or not 0 <= completed <= len(rows):
            raise ValueError("Staged DINOv2 cache has a different resume identity")
    else:
        completed = 0
        _write_json(journal, {"contract": contract, "rows": completed})

    shape = tuple(identity["shape"])
    byte_count = len(rows) * GRID * GRID * WIDTH * np.dtype(np.float16).itemsize + 128
    allocated = path.stat().st_blocks * 512 if path.exists() and completed else 0
    if shutil.disk_usage(stage).free < max(0, byte_count - allocated):
        raise OSError(f"Insufficient space for the {byte_count}-byte DINOv2 cache")
    if completed:
        array = np.load(path, mmap_mode="r+", allow_pickle=False)
        if array.shape != shape or array.dtype != np.float16:
            raise ValueError("Staged DINOv2 cache has a different array layout")
    else:
        array = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=shape)

    started = perf_counter()
    written = completed
    if completed < len(rows):
        torch.set_float32_matmul_precision("highest")
        if device.type == "cuda":
            torch.backends.cudnn.allow_tf32 = False
        model, mean, std, _ = load_teacher("dinov2", device, root / DINO_WEIGHTS)
        for images in batched(iter_pixels(root, rows[completed:]), batch_size):
            # 共享探针的 raw block-12 特征和逐 patch L2，缓存仅改变存储精度。
            features = extract_layers(model, images, mean, std, (LAYER,), batch_size)[LAYER]
            encoded = features.reshape(len(images), GRID * GRID, WIDTH).half().numpy()
            array[written : written + len(images)] = encoded
            written += len(images)
            if written - completed >= COMMIT_ROWS or written == len(rows):
                array.flush()
                _sync_file(path)
                _write_json(journal, {"contract": contract, "rows": written})
                completed = written
                elapsed = perf_counter() - started
                print(f"[dinov2] {written}/{len(rows)} images, {elapsed:.1f}s", flush=True)
        del model

    del array
    cached = np.load(path, mmap_mode="r", allow_pickle=False)
    if written != len(rows) or any(
        not np.isfinite(cached[start : start + 64]).all() for start in range(0, len(rows), 64)
    ):
        raise ValueError("Staged DINOv2 features did not pass full readback")
    return identity | {
        "array_sha256": hash_file(path),
        "device": str(device),
        "readback_rows": written,
        "elapsed_seconds": perf_counter() - started,
        "optimizer_updates": 0,
    }


def build_cache(
    root: Path,
    rows: list[JsonDict],
    manifest_sha256: str,
    device: torch.device,
    batch_size: int,
) -> JsonDict:
    """独占构建或校验现有缓存，并原子发布全量结果。

    Args:
        root: 项目根路径，含冻结图像与教师文件。
        rows: 与训练表示行顺序一致的已验证清单。
        manifest_sha256: 完整源清单摘要。
        device: 视觉教师执行设备。
        batch_size: 每次前向的图像张数。

    Raises:
        OSError/ValueError/RuntimeError: 独占锁、检查、写入或发布过程失败。

    Results:
        JsonDict: 通过全量回读或摘要复核的已发布索引。

    副作用:
        创建构建锁和可恢复的暂存数据，全量通过后发布缓存。
    """
    output = root / OUTPUT
    output.parent.mkdir(parents=True, exist_ok=True)
    sample_ids = [row["sample_id"] for row in rows]
    with output.with_suffix(".lock").open("ab") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists():
            _, published = verify_cache(root, sample_ids, manifest_sha256)
            return published
        stage = output.with_name(f".{output.name}-staging")
        identity = cache_identity(sample_ids, manifest_sha256)
        published = fill_stage(root, stage, rows, identity, device, batch_size)
        _write_json(stage / "index.json", published)
        stage.rename(output)
        (output / ".progress.json").unlink()
    return published


def main() -> None:
    """准备公开资产、构建全量缓存或核对已发布缓存。

    Raises:
        ValueError/OSError/RuntimeError: 参数、资产、设备、写入或校验不通过。

    副作用:
        按指定动作获取公开资产、运行冻结教师、写缓存或打印校验回执。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("assets", "build", "verify"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--base-url",
        choices=("https://huggingface.co", "https://hf-mirror.com"),
        default="https://huggingface.co",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    root = args.root.resolve()
    if args.operation == "assets":
        prepare_assets(root, args.base_url)
        print(json.dumps({"status": "assets_verified", "model_revision": DINO_REVISION}))
        return
    rows, manifest_sha256 = training_rows(root)
    if args.operation == "build":
        device = resolve_device(args.device, "fp32")
        identity = build_cache(root, rows, manifest_sha256, device, args.batch_size)
    else:
        _, identity = verify_cache(root, [row["sample_id"] for row in rows], manifest_sha256)
    print(json.dumps({"status": "verified", **identity}, indent=2))


if __name__ == "__main__":
    main()
