"""在 Mac 等待六组结果，回传并校验样图后允许 AutoDL 自动关机。"""

import argparse
import hashlib
import json
import shlex
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

REMOTE = "/root/autodl-tmp/minigen"
RUNS = "artifacts/runs/anime_faces_256/six_30k_v1"
OUTPUT = "artifacts/exports/anime-faces-b1/six_30k_v1"
ARMS = ("b1_30m_p2", "b2_30m_p2", "b1_50m_p2", "b2_50m_p2", "b1_50m_p1", "b2_50m_p1")
SSH = ("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "autodl")


def read_json(
    path: Path,
) -> dict:
    """读取一个已完成写入的 JSON 对象。

    Args:
        path: 本机元数据路径。

    Raises:
        OSError/ValueError: 文件不可读或 JSON 无效。

    Results:
        dict: 解析后的元数据。
    """
    return json.loads(path.read_text())


def digest(
    path: Path,
) -> str:
    """计算回传文件的 SHA-256。

    Args:
        path: 需要校验的文件。

    Raises:
        OSError: 文件无法读取。

    Results:
        str: 文件内容摘要。
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_export(
    root: Path,
) -> dict:
    """校验训练验收回执及全部生成图和匿名题卡，不读取解盲映射。

    Args:
        root: 本机项目根目录。

    Raises:
        OSError/ValueError/AssertionError: 回传不完整、身份或摘要不符。

    Results:
        dict: 可授权本轮完成后关机的本机校验标记。
    """
    output = root / OUTPUT
    acceptance = read_json(root / RUNS / "acceptance.json")
    assert acceptance["status"] == "verified"
    assert set(acceptance["arms"]) == set(ARMS)
    deck_path = output / "review/deck.json"
    deck = read_json(deck_path)
    assert len(deck["items"]) == 128
    count = 0
    for arm in ARMS:
        folder = output / "generation" / arm
        receipt = read_json(folder / "receipt.json")
        result = acceptance["arms"][arm]["result"]
        assert receipt["status"] == "completed" and receipt["checkpoint_step"] == 30000
        assert receipt["run_id"] == result["run_id"]
        assert receipt["image_count"] == len(receipt["records"]) == 128
        for row in receipt["records"]:
            assert digest(folder / row["image_path"]) == row["image_sha256"]
            count += 1
    cards = output / "review/cards"
    for card in deck["items"]:
        assert digest(cards / f"{card['id']}.png") == card["card_sha256"]
        assert set(card["image_sha256"]) == set("ABCDEF")
        for column, expected in card["image_sha256"].items():
            assert digest(cards / f"{card['id']}_{column}.png") == expected
    assert (output / "private/assignment.json").stat().st_size > 0
    return {
        "review_id": deck["review_id"],
        "deck_sha256": digest(deck_path),
        "all_png_hashes_verified": True,
        "training_acceptance_verified": True,
        "generation_png_count": count,
        "anonymous_png_count": 768,
        "anonymous_card_count": 128,
        "acceptance_sha256": digest(root / RUNS / "acceptance.json"),
        "verified_at_utc": datetime.now(UTC).isoformat(),
    }


def main() -> None:
    """等待最终采样，下载小型结果并发布关机条件。

    Raises:
        OSError/ValueError/AssertionError/CalledProcessError: 回传或验收失败。

    副作用:
        定期查询 SSH 状态，下载样图和日志，在本机和远端写校验标记。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    state_code = (
        "import json; from pathlib import Path; "
        f"p=Path({REMOTE + '/' + RUNS!r}); "
        "s=json.loads((p/'workflow.json').read_text()); "
        "s['acceptance_ready']=(p/'acceptance.json').exists(); print(json.dumps(s))"
    )
    command = shlex.join([REMOTE + "/.venv-cpu/bin/python", "-c", state_code])
    previous = None
    while True:
        poll = subprocess.run([*SSH, command], text=True, capture_output=True, timeout=45)
        if poll.returncode:
            print(f"SSH query failed: {poll.stderr.strip()}", flush=True)
            time.sleep(45)
            continue
        state = json.loads(poll.stdout)
        progress = {arm: row.get("step", 0) for arm, row in state.get("arms", {}).items()}
        milestone = state["status"], tuple((arm, step // 1000) for arm, step in progress.items())
        if milestone != previous:
            print(
                json.dumps(
                    {"utc": state.get("time_utc"), "status": state["status"], "steps": progress}
                ),
                flush=True,
            )
            previous = milestone
        if state["status"] == "awaiting_blind_review" and state["acceptance_ready"]:
            break
        time.sleep(45)
    for relative in (OUTPUT, RUNS):
        local = root / relative
        local.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "rsync",
                "-az",
                "--exclude=*.pt",
                "--exclude=*.pending",
                f"autodl:{REMOTE}/{relative}/",
                str(local) + "/",
            ],
            check=True,
        )
    marker = verify_export(root)
    encoded = json.dumps(marker, ensure_ascii=False, indent=2) + "\n"
    (root / RUNS / "local_export_verified.json").write_text(encoded)
    marker_code = (
        "import sys; from pathlib import Path; "
        f"p=Path({REMOTE + '/' + RUNS + '/local_export_verified.json'!r}); "
        "t=p.with_suffix('.pending'); t.write_text(sys.stdin.read()); t.replace(p)"
    )
    subprocess.run(
        [*SSH, shlex.join([REMOTE + "/.venv-cpu/bin/python", "-c", marker_code])],
        input=encoded,
        text=True,
        check=True,
    )
    print(
        "All final samples exported and verified; remote automatic shutdown is now permitted.",
        flush=True,
    )


if __name__ == "__main__":
    main()
