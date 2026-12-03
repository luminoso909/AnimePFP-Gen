"""在 Mac 回传四组正式评测素材，逐图核验后发布 AutoDL 关机条件。"""

import argparse
import hashlib
import json
import shlex
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

type JsonDict = dict[str, Any]

REMOTE = "/root/autodl-tmp/minigen"
OUTPUT = "artifacts/exports/anime-faces-b1/four_50m_30k_benchmark"
SCOPE = "configs/benchmark/anime_faces_v1_four_50m_30k.json"
ARMS = ("b1_50m_p2", "b2_50m_p2", "b1_50m_p1", "b2_50m_p1")
SSH = ("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "autodl")


def read_json(
    path: Path,
) -> JsonDict:
    """读取运行及导出元数据，不用于读取私有身份映射。

    Args:
        path: JSON 元数据文件路径。

    Raises:
        OSError/ValueError: 文件不可读或 JSON 格式不正确。

    Results:
        JsonDict: 解析得到的异构元数据。
    """
    return json.loads(path.read_text())


def digest(
    path: Path,
) -> str:
    """计算导出文件的完整 SHA-256。

    Args:
        path: 本机已下载的文件路径。

    Raises:
        OSError: 文件不可读取。

    Results:
        str: 十六进制内容摘要。
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_export(
    root: Path,
) -> JsonDict:
    """核对 1,024 张原图、匿名页与题卡，私有映射仅校验字节摘要。

    Args:
        root: Mac 项目根目录，包含冻结配置及回传结果。

    Raises:
        OSError/ValueError/AssertionError: 文件缺失、身份不符或内容摘要不一致。

    Results:
        JsonDict: 供远端核对的本机导出完成标记。
    """
    output = root / OUTPUT
    scope = read_json(root / SCOPE)
    scope_sha256 = digest(root / SCOPE)
    state = read_json(output / "workflow.json")
    deck_path = output / "review/deck.json"
    deck = read_json(deck_path)
    manifest_path = output / "review/export_manifest.json"
    manifest = read_json(manifest_path)
    assert state["status"] == "awaiting_export" and state["scope_sha256"] == scope_sha256
    assert state["deck_sha256"] == digest(deck_path)
    assert len(deck["items"]) == 208 and len({card["id"] for card in deck["items"]}) == 208
    assert manifest["review_id"] == deck["review_id"]
    assert manifest["image_count"] == 1024 and manifest["card_count"] == 208
    count = 0
    reference = None
    for arm in ARMS:
        folder = output / "generation" / arm
        receipt = read_json(folder / "receipt.json")
        spec = scope["candidates"][arm]
        assert receipt["arm"] == arm and receipt["status"] == "completed"
        assert receipt["checkpoint_step"] == 30000
        assert receipt["checkpoint_sha256"] == spec["checkpoint_sha256"]
        assert receipt["run_id"] == spec["run_id"]
        assert receipt["comparison_scope_sha256"] == scope_sha256
        assert receipt["benchmark_sha256"] == scope["benchmark_sha256"]
        assert receipt["rubric_sha256"] == scope["rubric_sha256"]
        assert receipt["sampling"] == scope["sampling"] and receipt["seeds"] == scope["seeds"]
        rows = receipt["records"]
        assert len(rows) == 256
        pairing = {
            "rows": [
                (row["id"], row["seed"], row["endpoint"], row["prompt"], row["noise_sha256"])
                for row in rows
            ],
            "condition_features_sha256": receipt["condition_features_sha256"],
            "condition_mask_sha256": receipt["condition_mask_sha256"],
            "seed_noise_sha256": receipt["seed_noise_sha256"],
        }
        if reference is None:
            reference = pairing
        assert pairing == reference
        for row in rows:
            assert digest(folder / row["image_path"]) == row["image_sha256"]
            count += 1
    required = {
        "review/blind_review.html",
        "review/deck.json",
        "review/score_template.json",
        "private/key.json",
    }
    assert required <= set(manifest["files"])
    for relative, expected in manifest["files"].items():
        path = output / relative
        assert path.resolve().is_relative_to(output.resolve())
        assert digest(path) == expected
    assert count == 1024
    return {
        "schema": "minigen.anime_four.local_export_verified.v1",
        "review_id": deck["review_id"],
        "scope_sha256": scope_sha256,
        "deck_sha256": digest(deck_path),
        "export_manifest_sha256": digest(manifest_path),
        "all_png_hashes_verified": True,
        "generation_png_count": count,
        "anonymous_card_count": 208,
        "review_files_verified": len(manifest["files"]),
        "verified_at_utc": datetime.now(UTC).isoformat(),
    }


def await_export_ready() -> None:
    """轮询远端采样状态，连续连接失败十五次后退出等待。

    Raises:
        RuntimeError: 连续 SSH 查询失败，或远端工作流已经失败。
        ValueError: SSH 返回的状态不是有效 JSON。

    副作用:
        查询 SSH，打印状态变化，并在两次查询间等待二十秒。
    """
    code = (
        "import json; from pathlib import Path; "
        f"p=Path({REMOTE + '/' + OUTPUT + '/workflow.json'!r}); "
        "print(p.read_text() if p.exists() else json.dumps({'status':'not_started'}))"
    )
    command = shlex.join([REMOTE + "/.venv-cpu/bin/python", "-c", code])
    failures = 0
    previous = None
    while True:
        try:
            poll = subprocess.run([*SSH, command], text=True, capture_output=True, timeout=40)
            status = json.loads(poll.stdout)["status"] if poll.returncode == 0 else None
        except subprocess.TimeoutExpired:
            status = None
        if status is None:
            failures += 1
            if failures >= 15:
                raise RuntimeError("AutoDL query failed fifteen times; results remain remote")
        else:
            failures = 0
            if status != previous:
                print(f"AutoDL four-model benchmark: {status}", flush=True)
                previous = status
            if status == "awaiting_export":
                return
            if status == "failed":
                raise RuntimeError("AutoDL sampling failed; inspect preserved workflow/log files")
        time.sleep(20)


def main() -> None:
    """等待 GPU 出图完成并回传已冻结的评测结果，不下载权重或环境。

    Raises:
        OSError/ValueError/AssertionError: 下载文件不能核验或标记无法保存。
        CalledProcessError: rsync 下载或完成标记上传失败。
        RuntimeError: 远端工作流失败或连续查询不可达。

    副作用:
        执行 SSH/rsync，下载图片与日志，校验后在本机和远端发布完成标记。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--pull-now", action="store_true", help="已完成采样时直接回传并核验")
    args = parser.parse_args()
    root = args.root.resolve()
    if not args.pull_now:
        await_export_ready()
    output = root / OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "rsync",
            "-az",
            "--partial",
            "--exclude=*.pt",
            "--exclude=*.safetensors",
            "--exclude=*.pending",
            "--exclude=local_export_verified.json",
            f"autodl:{REMOTE}/{OUTPUT}/",
            str(output) + "/",
        ],
        check=True,
    )
    marker = output / "local_export_verified.json"
    marker.write_text(json.dumps(verify_export(root), ensure_ascii=False, indent=2) + "\n")
    subprocess.run(
        ["rsync", "-az", str(marker), f"autodl:{REMOTE}/{OUTPUT}/local_export_verified.json"],
        check=True,
    )
    print(
        "All 1,024 PNGs and anonymous assets verified; automatic GPU shutdown permitted.",
        flush=True,
    )


if __name__ == "__main__":
    main()
