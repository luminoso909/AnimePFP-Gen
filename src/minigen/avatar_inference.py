"""从本地 AnimePFP-Gen 检查点和任意新标签生成头像，无需训练缓存或视觉教师。"""

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch import nn

from minigen._typing import JsonDict
from minigen.autoencoders.sdxl import FrozenVAE, hash_file, to_image
from minigen.conditioning.clip import FrozenCLIPText
from minigen.contracts import Condition
from minigen.samplers.flow import integrate
from minigen.training.checkpoint import CHECKPOINT_SCHEMA, FLOW_OBJECTIVE, run_identity
from minigen.training.config import build_model
from minigen.training.runtime import resolve_device

_LOCKS = Path(__file__).resolve().parents[2] / "configs" / "models"


@dataclass
class _Backbone:
    """保存最近使用的只读生成网络、缓存身份和训练来源。

    Args:
        model: 已冻结、使用 FP32 的速度网络。
        key: 检查点绝对路径、字节数、修改时间戳、权重类型和设备。
        metadata: 生成记录使用的哈希、运行身份、架构和训练步数。
    """

    model: nn.Module
    key: tuple[Path, int, int, str, str]
    metadata: JsonDict


class AvatarGenerator:
    """复用同一推理会话中最近使用的一份主干、文本编码器和解码器。"""

    def __init__(self) -> None:
        """创建空会话，第一次生成时才读取权重并分配设备内存。"""
        self._backbone: _Backbone | None = None
        self._clip: FrozenCLIPText | None = None
        self._clip_dir: Path | None = None
        self._vae: FrozenVAE | None = None
        self._vae_key: tuple[Path, str] | None = None

    def _load_backbone(
        self,
        path: Path,
        weights: str,
        device: str,
    ) -> _Backbone:
        """按检查点内的真实架构构建模型，仅装入指定的在线或 EMA 权重。

        Args:
            path: 可信 AnimePFP-Gen 训练检查点的绝对路径。
            weights: ema 或 online。
            device: 已验证可用的推理设备名。

        Raises:
            OSError: 检查点不可读。
            ValueError: 不是支持的 Flow 头像检查点或权重选择不合法。
            KeyError/RuntimeError: 配置或权重不全，或状态形状与配置不匹配。

        Results:
            _Backbone: 就绪的生成主干与来源信息。

        副作用:
            更换检查点时释放先前缓存的主干并缓存新模型。
        """
        stat = path.stat()
        key = (path, stat.st_size, stat.st_mtime_ns, weights, device)
        if self._backbone is not None and self._backbone.key == key:
            return self._backbone
        if weights not in {"ema", "online"}:
            raise ValueError("权重类型必须是 ema 或 online。")
        self._backbone = None
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if (
            not isinstance(state, dict)
            or state.get("schema") != CHECKPOINT_SCHEMA
            or state.get("objective") != FLOW_OBJECTIVE
        ):
            raise ValueError("请选择 AnimePFP-Gen 的 Flow 训练检查点（step_*.pt）。")
        spec = state["config"]["model"]
        if (spec.get("in_channels"), spec.get("latent_size"), spec.get("text_dim")) != (4, 32, 512):
            raise ValueError("该页面支持使用 SDXL VAE、CLIP-B/32 的 256×256 头像主干。")
        with torch.device("meta"):
            model = build_model(spec)
        model.load_state_dict(
            state["ema" if weights == "ema" else "model"], strict=True, assign=True
        )
        model.eval().requires_grad_(False).to(device=device, dtype=torch.float32)
        source: JsonDict = {
            "checkpoint": str(path),
            "checkpoint_sha256": hash_file(path),
            "checkpoint_step": int(state["step"]),
            "run_id": run_identity(state["contract"]),
            "model_config": spec,
        }
        self._backbone = _Backbone(model, key, source)
        return self._backbone

    def _components(
        self,
        clip_dir: Path,
        vae_dir: Path,
        device: str,
    ) -> tuple[FrozenCLIPText, FrozenVAE]:
        """读取选定的本地目录，沿用正式采样的文件校验和冻结组件。

        Args:
            clip_dir: 含权重、词表和配置的 CLIP 文本目录。
            vae_dir: 含权重和配置的 SDXL VAE 目录。
            device: VAE 解码设备。文本塔沿用归档采样的 CPU FP32 编码。

        Raises:
            OSError/ValueError: 组件文件缺失或与项目锁定版本不匹配。
            ImportError/RuntimeError: 缺少推理依赖或组件加载失败。

        Results:
            tuple[FrozenCLIPText, FrozenVAE]: 冻结的文本塔和自编码器。

        副作用:
            缓存最近请求的组件，更换设备时重新加载解码器。
        """
        if self._clip is None or self._clip_dir != clip_dir:
            self._clip = FrozenCLIPText.from_lock(
                _LOCKS / "clip_text.json", root=clip_dir.parent, local_dir=clip_dir
            )
            self._clip_dir = clip_dir
        if self._vae is None or self._vae_key != (vae_dir, device):
            self._vae = FrozenVAE.load(
                vae_dir.parent, _LOCKS / "sdxl_vae.json", device=device, local_dir=vae_dir
            )
            self._vae_key = (vae_dir, device)
        return self._clip, self._vae

    @torch.inference_mode()
    def generate(
        self,
        *,
        checkpoint: Path,
        clip_dir: Path,
        vae_dir: Path,
        prompt: str,
        weights: str = "ema",
        sampler: str = "euler",
        steps: int = 40,
        cfg: float = 3.0,
        seed: int = 5001,
        noise_scale: float = 1.0,
        count: int = 1,
        device: str = "auto",
    ) -> tuple[list[Image.Image], JsonDict]:
        """编码输入文本，从独立种子的高斯初噪积分，再解码为 256×256 RGB 头像。

        Args:
            checkpoint: 包含架构和训练状态的本地 AnimePFP-Gen 检查点文件。
            clip_dir: 锁定版本 CLIP 文本塔和词表所在目录。
            vae_dir: 锁定版本 VAE 的本地目录。
            prompt: 原样传入 CLIP 的文本，最多 75 个内容 token，可为空条件。
            weights: ema 为滑动平均权重，online 为同一检查点的在线主干权重。
            sampler: euler 或 heun。
            steps: 正整数积分步数。Heun 每步有两次速度评估。
            cfg: 非负的文字引导强度，0 仅空条件，1 仅使用原始条件预测。
            seed: 第一张头像的随机种子；后续每张加一。
            noise_scale: 初始标准高斯噪声的非负倍率，1 对应训练分布。
            count: 需要生成的张数，逐张解码以限制峰值内存。
            device: auto、cpu、mps 或 cuda。

        Raises:
            ValueError: 非法设置、过长文本、组件或模型身份不符。
            OSError/ImportError/RuntimeError: 权重不可读、缺少依赖或设备执行失败。
            FloatingPointError: 速度积分或 VAE 解码结果出现非有限数。

        Results:
            tuple[list[Image.Image], JsonDict]: 按种子排列的 RGB 图和可写入 JSON 的采样记录。
                seeds、noise_sha256 分别逐图记录实际种子和缩放后的 FP32 初噪哈希。
                solver_nfe、model_evaluations 是每张图的积分器和主干求值数。

        副作用:
            首次使用模型或组件时读取权重并缓存。此入口不会写入图片。
        """
        if type(count) is not int or count < 1:
            raise ValueError("生成张数必须是正整数。")
        if type(seed) is not int or not 0 <= seed <= 2**63 - count:
            raise ValueError("每张图的种子须在 0 至 2⁶³−1 之间。")
        if not math.isfinite(noise_scale) or noise_scale < 0:
            raise ValueError("初噪倍率必须是非负有限数。")
        if type(steps) is not int or steps < 1 or sampler not in {"euler", "heun"}:
            raise ValueError("采样器须为 Euler 或 Heun，步数须为正整数。")
        if not math.isfinite(cfg) or cfg < 0:
            raise ValueError("CFG 必须是非负有限数。")
        actual = str(resolve_device(device, "fp32"))
        clip_dir, vae_dir = (p.expanduser().resolve() for p in (clip_dir, vae_dir))
        backbone = self._load_backbone(checkpoint.expanduser().resolve(), weights, actual)
        clip, vae = self._components(clip_dir, vae_dir, actual)
        encoded = clip.encode(["", prompt])
        # 与训练缓存的 FP16 存储精度一致；积分、解码仍使用 FP32。
        features = encoded.features.half().float().to(actual)
        masks = encoded.mask.to(actual)
        blank, condition = Condition(features[:1], masks[:1]), Condition(features[1:], masks[1:])
        seeds = list(range(seed, seed + count))
        images: list[Image.Image] = []
        hashes: list[str] = []
        for image_seed in seeds:
            rng = torch.Generator(device="cpu").manual_seed(image_seed)
            initial = torch.randn((1, 4, 32, 32), generator=rng, dtype=torch.float32) * noise_scale
            hashes.append(
                hashlib.sha256(initial.numpy().astype("<f4", copy=False).tobytes()).hexdigest()
            )
            out = integrate(
                backbone.model, initial.to(actual), condition, blank, steps, cfg, sampler
            )
            decoded = vae.decode(out.samples)[0]
            if not torch.isfinite(decoded).all():
                raise FloatingPointError("VAE 解码出现非有限数，未保存该批图片。")
            images.append(to_image(decoded))
        return images, {
            **backbone.metadata,
            "prompt": prompt,
            "prompt_tokens": int(masks[1].sum().item()) - 2,
            "weights": weights,
            "sampler": sampler,
            "steps": steps,
            "cfg": cfg,
            "noise_scale": noise_scale,
            "count": count,
            "seed": seed,
            "seeds": seeds,
            "noise_sha256": hashes,
            "device": actual,
            "precision": "fp32",
            "solver_nfe": out.solver_nfe,
            "model_evaluations": out.model_evaluations,
            "clip_dir": str(clip_dir),
            "clip_revision": clip.identity["revision"],
            "vae_dir": str(vae_dir),
            "vae_revision": vae.identity["revision"],
            "image_size": [256, 256],
            "torch_version": str(torch.__version__),
        }
