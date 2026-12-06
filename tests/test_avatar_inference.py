"""用微型生成主干验证网页推理的权重选择、种子和初噪设置，无需外部权重。"""

from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn

from minigen.avatar_inference import AvatarGenerator
from minigen.conditioning.clip import CLIPCondition
from minigen.training.checkpoint import CHECKPOINT_SCHEMA, FLOW_OBJECTIVE
from minigen.training.config import build_model


def test_avatar_seed_weight_selection_and_receipt(
    tmp_path: Path,
) -> None:
    """同种子单张和多张应一致，实际采样须采用所选权重和设置。

    Args:
        tmp_path: 用于写入微型训练检查点的测试目录。

    Raises:
        AssertionError: 图片、回执、文本传递或在线权重选择与请求不符。

    副作用:
        写入临时模型检查点，仅在测试过程中替换两种冻结组件。
    """
    spec = {
        "architecture": "b0",
        "in_channels": 4,
        "latent_size": 32,
        "text_dim": 512,
        "patch_size": 4,
        "hidden_size": 16,
        "num_heads": 2,
        "depth": 1,
    }
    ema = build_model(spec).state_dict()
    online = {**ema, "final_projection.bias": ema["final_projection.bias"] + 0.4}
    path = tmp_path / "avatar.pt"
    torch.save(
        {
            "schema": CHECKPOINT_SCHEMA,
            "objective": FLOW_OBJECTIVE,
            "config": {"model": spec},
            "contract": {"purpose": "unit-test"},
            "step": 30_000,
            "model": online,
            "ema": ema,
        },
        path,
    )
    text = Mock(identity={"revision": "test-text"})
    text.encode.return_value = CLIPCondition(
        torch.zeros(2, 3, 512),
        torch.ones(2, 3, dtype=torch.bool),
        torch.zeros(2, 3, dtype=torch.long),
    )
    decoder = nn.Conv2d(4, 3, 1, bias=False)
    with torch.no_grad():
        decoder.weight.copy_(torch.eye(3, 4).view(3, 4, 1, 1))
    vae = Mock(identity={"revision": "test-decoder"})
    vae.decode = nn.Sequential(decoder, nn.Upsample(scale_factor=8, mode="nearest"))
    engine = AvatarGenerator()
    args = dict(
        checkpoint=path,
        clip_dir=tmp_path,
        vae_dir=tmp_path,
        device="cpu",
        steps=1,
        prompt="one girl, portrait, blue eyes",
    )
    with patch.object(engine, "_components", return_value=(text, vae)):
        pair, m = engine.generate(**args, seed=51, count=2, sampler="heun", cfg=3)
        single, replay = engine.generate(**args, seed=52, sampler="heun", cfg=3)
        changed, online_meta = engine.generate(**args, seed=52, weights="online")
        _, scaled = engine.generate(**args, seed=52, noise_scale=0.5)
    assert text.encode.call_args.args == (["", args["prompt"]],)
    assert m["seeds"] == [51, 52] and (m["solver_nfe"], m["model_evaluations"]) == (2, 4)
    assert m["noise_sha256"][1] == replay["noise_sha256"][0] == online_meta["noise_sha256"][0]
    assert scaled["noise_sha256"] != replay["noise_sha256"]
    assert single[0].mode == "RGB" and single[0].size == (256, 256)
    assert pair[1].tobytes() == single[0].tobytes() != changed[0].tobytes()
    assert online_meta["weights"] == "online" and online_meta["checkpoint_step"] == 30_000


def test_avatar_rejects_invalid_noise_and_seed_before_loading(
    tmp_path: Path,
) -> None:
    """输入非法时直接报告字段错误，不尝试读取本地权重。

    Args:
        tmp_path: 代替未准备的模型目录。

    Raises:
        AssertionError: 非法初噪或会溢出的批内种子被接受。
    """
    request = dict(checkpoint=tmp_path, clip_dir=tmp_path, vae_dir=tmp_path, prompt="blue eyes")
    with pytest.raises(ValueError, match="初噪倍率"):
        AvatarGenerator().generate(**request, noise_scale=float("nan"))
    with pytest.raises(ValueError, match="种子"):
        AvatarGenerator().generate(**request, seed=2**63 - 1, count=2)
