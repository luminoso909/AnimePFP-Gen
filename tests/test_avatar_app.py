"""不依赖大权重，检查本地工作台表单、请求范围与结果保存。"""

import json
from http.client import HTTPMessage
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from minigen._typing import JsonDict
from minigen.avatar_app import AvatarHandler, AvatarServer, GenerationForm


def form_fields(
    root: Path,
) -> JsonDict:
    """生成临时目录内的最小表单数据。

    Args:
        root: 临时输出根目录。

    Results:
        JsonDict: 包括全部参数的测试输入。
    """
    return dict(
        prompt="blue eyes",
        checkpoint=str(root / "step.pt"),
        clip_dir=str(root / "CLIP"),
        vae_dir=str(root / "VAE"),
        output_dir=str(root / "头像"),
        weights="ema",
        sampler="euler",
        cfg=3,
        steps=40,
        count=1,
        seed=5001,
        noise_scale=1.0,
        device="cpu",
    )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("steps", 0),
        ("steps", 1.5),
        ("count", True),
        ("cfg", float("nan")),
        ("seed", -1),
        ("noise_scale", -1.0),
        ("sampler", "unknown"),
        ("output_dir", ""),
        ("checkpoint", "https://x"),
    ],
)
def test_invalid_form(
    tmp_path: Path,
    key: str,
    value: str | int | float,
) -> None:
    """拒绝无法对应到实际本地采样的输入。

    Args:
        tmp_path: 临时目录。
        key: 待修改的表单字段。
        value: 对应的非法值。
    """
    with pytest.raises(ValueError):
        GenerationForm.parse(form_fields(tmp_path) | {key: value})


def test_preview_and_saved_files(
    tmp_path: Path,
) -> None:
    """同样设置生成两次，确认两次输出互相独立，图片与参数记录可读。

    Args:
        tmp_path: 存放测试图片的临时目录。

    Raises:
        AssertionError: 文件、种子、隐私边界或保存记录与约定不符。
    """
    form = GenerationForm.parse(form_fields(tmp_path) | {"prompt": "", "cfg": 0})
    # 这里仅验证服务层的持久化和预览映射，真实权重另以本机端到端采样验收。
    server = object.__new__(AvatarServer)
    server.previews = {}
    server.engine = SimpleNamespace(
        generate=lambda **kw: (
            [Image.new("RGB", (256, 256))],
            {"seeds": [kw["seed"]], "device": kw["device"]},
        )
    )
    first, second = server.generate(form), server.generate(form)
    assert first["receipt"] != second["receipt"]
    record = json.loads(Path(first["receipt"]).read_text())
    image = first["images"][0]
    assert Path(image["path"]).parent.parent == form.output_dir
    assert server.previews[image["url"]] == Path(image["path"])
    assert image["path"] not in image["url"] and "url" not in record["images"][0]
    with Image.open(image["path"]) as pic:
        assert pic.size == (256, 256) and pic.format == "PNG"
    assert record["parameters"]["cfg"] == 0 and record["inference"]["seeds"] == [5001]


@pytest.mark.parametrize(
    ("host", "origin", "valid"),
    [
        ("localhost:7890", "http://localhost:7890", True),
        ("127.0.0.1:7890", None, True),
        ("localhost:7890", "http://outside.invalid", False),
        ("outside.invalid", None, False),
    ],
)
def test_local_origin(
    host: str,
    origin: str | None,
    valid: bool,
) -> None:
    """确认只有本机来源可以调用生成表单。

    Args:
        host: HTTP Host 头。
        origin: 可选浏览器来源。
        valid: 预期是否允许。

    Raises:
        AssertionError: 请求范围与预期不符。
    """
    handler = object.__new__(AvatarHandler)
    handler.server = SimpleNamespace(server_port=7890)
    handler.headers = HTTPMessage()
    handler.headers["Host"] = host
    if origin is not None:
        handler.headers["Origin"] = origin
    assert handler.local_request() is valid
