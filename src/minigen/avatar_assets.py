"""为本地头像生成页面定位已归档的训练权重和冻结组件，提供项目采样默认值。"""

import json
import os
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
# 与结题报告的基线及两组训练里程碑一致。只展示在机器上能找到的权重。
_PRESETS = (
    ("B2 50M · patch1 · Uniform 30k（主基线）", "six_30k_v1/b2_50m_p1", 30_000),
    ("B2 50M · patch1 · 全程 REPA 30k", "b2_50m_p1_repa_zero_dinov2_l12", 30_000),
    ("B1 50M · patch1 · Uniform 30k", "six_30k_v1/b1_50m_p1", 30_000),
    ("B1 50M · patch2 · Uniform 30k", "six_30k_v1/b1_50m_p2", 30_000),
    ("B2 50M · patch2 · Uniform 30k", "six_30k_v1/b2_50m_p2", 30_000),
    ("B2 50M · patch1 · Uniform 25k", "six_30k_v1/b2_50m_p1", 25_000),
    ("B2 50M · patch1 · Uniform 20k", "six_30k_v1/b2_50m_p1", 20_000),
    ("B2 50M · patch1 · 全程 REPA 20k", "b2_50m_p1_repa_zero_dinov2_l12", 20_000),
    ("B2 50M · patch1 · Uniform 10k", "six_30k_v1/b2_50m_p1", 10_000),
    ("B2 50M · patch1 · 全程 REPA 10k", "b2_50m_p1_repa_zero_dinov2_l12", 10_000),
)


def _artifact_roots() -> list[Path]:
    """按显式配置、当前项目和本机归档的位置查找可读取的 artifacts 目录。

    Results:
        list[Path]: 待查目录的绝对路径，按优先级去重。显式指定时仅查指定位置。
    """
    override = os.getenv("ANIMEPFP_GEN_ARCHIVE") or os.getenv("MINIGEN_ARCHIVE")
    if override:
        explicit = Path(override).expanduser()
        candidates = [explicit, explicit / "artifacts"]
    else:
        archives = Path.home() / "projects" / "assets"
        candidates = [
            _REPO / "artifacts",
            Path.cwd() / "artifacts",
            archives / "AnimePFP-Gen" / "artifacts",
            archives / "aminePFPgen" / "artifacts",
            archives / "aminegen" / "artifacts",
        ]
    return list(dict.fromkeys(p.resolve() for p in candidates if p.is_dir()))


def _component_dir(
    roots: list[Path],
    name: str,
) -> str:
    """根据仓库中的锁定版本查找带齐权重和配置文件的本地目录。

    Args:
        roots: 可用的 artifacts 根目录，按优先级排列。
        name: 组件锁名称，使用 clip_text 或 sdxl_vae。

    Raises:
        json.JSONDecodeError: 组件锁存在但不符合 JSON 格式。
        KeyError: 组件锁缺少 local_path 或 files。
        ValueError: 组件锁中的路径未以 artifacts 开头。

    Results:
        str: 首个完整目录的路径。没有发现时返回空串供界面手填。
    """
    lock_path = _REPO / "configs" / "models" / f"{name}.json"
    if not lock_path.is_file():
        return ""
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    relative = Path(lock["local_path"]).relative_to("artifacts")
    for root in roots:
        directory = root / relative
        if all((directory / file).is_file() for file in lock["files"]):
            return str(directory)
    return ""


def discover_defaults() -> dict[str, object]:
    """返回本机真实可选的头像权重、运行设备和生成表单的初始内容。

    Results:
        dict[str, object]: 可直接序列化为 JSON 的表单默认值。
            models: 含 label 和 path 的选项，主基线在前，仅列出现存归档。
            checkpoint、clip_dir、vae_dir: 权重文件及两份冻结组件目录，缺失时留空。
            output_dir: 默认写到用户图片目录的 AnimePFP-Gen 子目录，此处不创建。
            prompt、sampler、steps、cfg、seed、noise_scale、count、weights: 采样设置。
            device、devices: 首选设备与可选设备，由当前 PyTorch 进程实际探测。
    """
    import torch

    roots = _artifact_roots()
    models: list[dict[str, str]] = []
    for label, run, step in _PRESETS:
        relative = Path("runs/anime_faces_256") / run / f"step_{step:06d}.pt"
        for root in roots:
            path = root / relative
            if path.is_file():
                models.append({"label": label, "path": str(path)})
                break
    devices = []
    if torch.cuda.is_available():
        devices.append("cuda")
    if torch.backends.mps.is_available():
        devices.append("mps")
    devices.append("cpu")
    return {
        "models": models,
        "checkpoint": models[0]["path"] if models else "",
        "clip_dir": _component_dir(roots, "clip_text"),
        "vae_dir": _component_dir(roots, "sdxl_vae"),
        "output_dir": str(Path.home() / "Pictures" / "AnimePFP-Gen"),
        "prompt": "one girl, portrait, blue eyes, black hair, smile",
        "sampler": "euler",
        "steps": 40,
        "cfg": 3.0,
        "seed": 5001,
        "noise_scale": 1.0,
        "count": 1,
        "device": devices[0],
        "devices": devices,
        "weights": "ema",
    }
