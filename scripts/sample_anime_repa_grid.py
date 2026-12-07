"""在 Mac 上复现六组实验的开发题，复用 Uniform 原图，只采样全程 REPA。"""

import argparse
import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path

import torch
from torchvision.utils import save_image

from minigen.autoencoders.sdxl import FrozenVAE, hash_file
from minigen.conditioning.clip import FrozenCLIPText
from minigen.contracts import Condition
from minigen.samplers.flow import integrate
from minigen.training.config import build_model


@torch.inference_mode()
def main() -> None:
    """核对原始标签、初噪和权重，按采样设置保存结果。

    Raises:
        ValueError: 来源、噪声或生成图不匹配。
    副作用:
        读取本地归档，在输出目录写入 PNG 和逐组校验回执。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, default=Path.home() / "projects/assets/AnimePFP-Gen"
    )
    parser.add_argument("--output", type=Path, default=Path("reports/raw/repa_grid"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    assets = args.archive / "artifacts"
    exports = assets / "exports/anime-faces-b1"
    uniform = exports / "six_30k_v1/generation/b2_50m_p1"
    anchor = exports / "b2_p1_repa_zero/milestones/repa_zero/step_030000"
    ref = json.loads((uniform / "receipt.json").read_text())
    old = json.loads((anchor / "receipt.json").read_text())
    labels = old["records"]
    args.output.mkdir(parents=True, exist_ok=True)
    initial = args.output / "initial.f32"
    # 同种子在 ARM 与 x86 上的正态变换有舍入差异，按原端 AVX2 算法复现。
    if not initial.exists():
        uniform_draws = torch.rand(65536, generator=torch.Generator().manual_seed(5001))
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "normal"
            subprocess.run(
                [
                    "clang++",
                    "-arch",
                    "x86_64",
                    "-O3",
                    "-mavx2",
                    "-mfma",
                    "-ffp-contract=fast",
                    "-DCPU_CAPABILITY_AVX2",
                    "-I",
                    str(Path(torch.__file__).parent / "include"),
                    str(root / "scripts/anime_seed5001_avx.cpp"),
                    "-o",
                    str(binary),
                ],
                check=True,
            )
            raw = subprocess.check_output([str(binary)], input=uniform_draws.numpy().tobytes())
            initial.write_bytes(raw)
    noise = torch.from_file(str(initial), size=65536).reshape(16, 4, 32, 32)
    keys = ("index", "sample_id", "caption", "noise_sha256")
    for i, tag in enumerate(labels):
        if hashlib.sha256(noise[i].numpy().tobytes()).hexdigest() != tag["noise_sha256"]:
            raise ValueError("初噪不匹配")
    for row in ref["records"]:
        if any(row[k] != labels[row["index"]][k] for k in keys):
            raise ValueError("题目不匹配")
        if hash_file(uniform / row["image_path"]) != row["image_sha256"]:
            raise ValueError("Uniform 原图不匹配")
    ckpt = assets / "runs/anime_faces_256/b2_50m_p1_repa_zero_dinov2_l12/step_030000.pt"
    if hash_file(ckpt) != old["checkpoint_sha256"] or len(ref["records"]) != 128:
        raise ValueError("权重或样本数不匹配")
    state = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)
    if state["step"] != 30000 or state["config"]["model"] != ref["model_config"]:
        raise ValueError("模型不匹配")
    model = build_model(ref["model_config"])
    model.load_state_dict(state["ema"], strict=True)
    model.eval().requires_grad_(False).to("mps")
    del state
    locks = root / "configs/models"
    clip = FrozenCLIPText.from_lock(locks / "clip_text.json", root=args.archive)
    encoded = clip.encode([""] + [row["caption"] for row in labels])
    # 原训练缓存以 FP16 保存，采样时提升为 FP32。
    features = encoded.features.half().float().to("mps")
    masks = encoded.mask.to("mps")
    blank = Condition(features[:1], masks[:1])
    del clip
    vae = FrozenVAE.load(args.archive, locks / "sdxl_vae.json", device="mps")
    for g in (3, 0, 1, 5):
        for method, steps in (("euler", 40), ("heun", 20)):
            dest = args.output / f"cfg{g}_{method}{steps}"
            dest.mkdir(parents=True, exist_ok=True)
            receipt = dest / "receipt.json"
            if receipt.exists():
                prev = json.loads(receipt.read_text())
                if len(prev["records"]) != 16 or any(
                    hash_file(dest / r["image_path"]) != r["image_sha256"] for r in prev["records"]
                ):
                    raise ValueError("已有样图校验失败")
                continue
            start = time.monotonic()
            rows = []
            for i in range(0, 16, 4):
                cond = Condition(features[i + 1 : i + 5], masks[i + 1 : i + 5])
                out = integrate(
                    model, noise[i : i + 4].to("mps"), cond, blank, steps, float(g), method
                )
                images = vae.decode(out.samples).cpu()
                if not torch.isfinite(images).all():
                    raise ValueError("图像出现非有限值")
                for j, image in enumerate(images):
                    tag = labels[i + j]
                    path = dest / tag["image_path"]
                    save_image((image.clamp(-1, 1) + 1) / 2, path)
                    rows.append(tag | {"image_sha256": hash_file(path)})
                print(dest.name, len(rows), round(time.monotonic() - start, 1), flush=True)
            meta = dict(
                checkpoint_sha256=old["checkpoint_sha256"],
                weights="ema",
                step=30000,
                device="mps",
                torch_version=str(torch.__version__),
                precision="fp32",
                seed=5001,
                guidance=g,
                method=method,
                steps=steps,
                solver_nfe=out.solver_nfe,
                model_evaluations=out.model_evaluations,
                records=rows,
                elapsed_seconds=time.monotonic() - start,
            )
            receipt.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
