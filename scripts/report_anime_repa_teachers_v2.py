"""汇总两组冻结教师探针，按原样本选层，并绘制确认组的局部图像对照。"""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path
from statistics import median

from PIL import Image, ImageDraw, ImageFont
from probe_anime_repa_teachers_v2 import (
    DEFAULT_OUTPUT,
    LAYERS,
    PROBE_CONFIG,
    REGIONS,
    cohort_items,
    make_inputs,
    read_json,
)

from minigen._typing import JsonDict

COHORTS = ("legacy", "confirmation")
EYE_REGIONS = ("eye", "iris")
SAMPLES = 32
CONFIRM_MIN = 24
MIN_LOCALITY = 1.5
REGION_LABELS = {"eye": "Eye position", "iris": "Iris shape", "nose_mouth": "Nose and mouth"}


def load_receipts(
    output: Path,
) -> dict[tuple[str, str], JsonDict]:
    """回读四组探针回执并验证头像、像素变体与冻结设置的配对关系。

    Args:
        output: 逐教师、逐样本组的 JSON 回执目录。

    Raises:
        OSError/ValueError/KeyError: 回执缺失、身份不全或未与另一教师的输入配对。

    Results:
        dict: 以样本组和教师名称为键的完整回执。
    """
    receipts = {}
    for cohort in COHORTS:
        for teacher, layers in LAYERS.items():
            record = read_json(output / f"{teacher}_{cohort}.json")
            if (
                record["teacher"] != teacher
                or record["cohort"] != cohort
                or record["layers"] != list(layers)
                or len(record["rows"]) != SAMPLES
                or len({row["group_id"] for row in record["rows"]}) != SAMPLES
                or record["images"] != SAMPLES * 10
                or record["optimizer_updates"] != 0
                or record["feature_grid"] != 24
                or record["input_resolution"] != 336
                or record["feature_dtype"] != "float32"
            ):
                raise ValueError(f"Unexpected inputs or runtime in {teacher}/{cohort}")
            receipts[cohort, teacher] = record
        clip = receipts[cohort, "clip"]
        dino = receipts[cohort, "dinov2"]
        for key in ("annotation_sha256", "probe_config_sha256", "device"):
            if clip[key] != dino[key]:
                raise ValueError(f"Paired comparison changed {key} in {cohort}")
        identity = ("sample_id", "group_id", "input_sha256", "stratum", "variants_sha256")
        for clip_row, dino_row in zip(clip["rows"], dino["rows"], strict=True):
            if any(clip_row[key] != dino_row[key] for key in identity):
                raise ValueError(f"Paired image or variant mismatch: {clip_row['sample_id']}")
    legacy = {row["group_id"] for row in receipts["legacy", "clip"]["rows"]}
    fresh = {row["group_id"] for row in receipts["confirmation", "clip"]["rows"]}
    if legacy & fresh:
        raise ValueError("Legacy and confirmation cohorts overlap by near-duplicate group")
    return receipts


def aggregate(
    receipts: dict[tuple[str, str], JsonDict],
) -> list[JsonDict]:
    """逐层统计几何强于色偏的张数、响应中位数与空间局部性。

    Args:
        receipts: 已校验配对的四份探针回执。

    Results:
        list: 各样本组、教师、层和部位的长表记录。
    """
    records = []
    for (cohort, teacher), receipt in receipts.items():
        for layer in receipt["layers"]:
            for region in REGIONS:
                scores = [row["scores"][str(layer)][region] for row in receipt["rows"]]
                wins = [score["geometry_roi"] > score["photometric_roi"] for score in scores]
                records.append(
                    {
                        "cohort": cohort,
                        "teacher": teacher,
                        "layer": layer,
                        "region": region,
                        "samples": len(scores),
                        "geometry_wins": sum(wins),
                        "median_geometry_to_color": median(
                            score["geometry_vs_photometric_ratio"] for score in scores
                        ),
                        "wins_with_locality": sum(
                            wins[index] and score["roi_vs_exterior_ratio"] >= MIN_LOCALITY
                            for index, score in enumerate(scores)
                        ),
                        "locality_passes": sum(
                            score["roi_vs_exterior_ratio"] >= MIN_LOCALITY for score in scores
                        ),
                        "geometry_to_resample_passes": sum(
                            score["geometry_vs_resample_ratio"] >= 1.5 for score in scores
                        ),
                        "median_locality": median(
                            score["roi_vs_exterior_ratio"] for score in scores
                        ),
                        "matched_color_pixels": sum(
                            0.9 <= score["photometric_pixel_ratio"] <= 1.1 for score in scores
                        ),
                    }
                )
    return records


def choose_candidate(
    stats: list[JsonDict],
) -> JsonDict:
    """按原组筛选一个候选，随后在新组检验预设的两项确认门槛。

    Args:
        stats: 每组各层和部位的统计长表。

    Results:
        JsonDict: 原组排序、首选层、新组确认张数和通过与否。
    """
    lookup = {(s["cohort"], s["teacher"], s["layer"], s["region"]): s for s in stats}
    ranking = []
    for teacher, layers in LAYERS.items():
        for layer in layers:
            legacy = {region: lookup["legacy", teacher, layer, region] for region in REGIONS}
            ranking.append(
                {
                    "teacher": teacher,
                    "layer": layer,
                    "min_eye_wins": min(legacy[r]["geometry_wins"] for r in EYE_REGIONS),
                    "nose_mouth_wins": legacy["nose_mouth"]["geometry_wins"],
                    "min_eye_median": min(
                        legacy[r]["median_geometry_to_color"] for r in EYE_REGIONS
                    ),
                }
            )
    ranking.sort(
        key=lambda item: (item["min_eye_wins"], item["nose_mouth_wins"], item["min_eye_median"]),
        reverse=True,
    )
    candidate = ranking[0]
    confirmation = {
        region: lookup["confirmation", candidate["teacher"], candidate["layer"], region][
            "wins_with_locality"
        ]
        for region in EYE_REGIONS
    }
    return {
        "legacy_ranking": ranking,
        "legacy_candidate": candidate,
        "confirmation_wins_with_locality": confirmation,
        "minimum_confirmation_per_eye_region": CONFIRM_MIN,
        "minimum_locality_ratio": MIN_LOCALITY,
        "confirmed": all(count >= CONFIRM_MIN for count in confirmation.values()),
    }


def example_rows(
    receipt: JsonDict,
    layer: int,
    region: str,
) -> list[tuple[str, JsonDict]]:
    """从确认组取通过与未通过子组各一个中位例，以配对裕量固定排序。

    Args:
        receipt: 候选教师在确认组的逐图回执。
        layer: 候选教师层号。
        region: 要展示局部的部位。

    Results:
        list: 按组类别标记的代表性回执行。仅有一类时再给出最低裕量样本。
    """
    rows = {"Pass": [], "Below threshold": []}
    for row in receipt["rows"]:
        score = row["scores"][str(layer)][region]
        localized = score["roi_vs_exterior_ratio"] >= MIN_LOCALITY
        wins = score["geometry_roi"] > score["photometric_roi"]
        key = "Pass" if wins and localized else "Below threshold"
        margin = min(
            score["geometry_vs_photometric_ratio"], score["roi_vs_exterior_ratio"] / MIN_LOCALITY
        )
        rows[key].append((margin, row["sample_id"], row))
    selected = []
    for name, group in rows.items():
        if group:
            group.sort(key=lambda item: (item[0], item[1]))
            selected.append((f"{name} · median", group[len(group) // 2][2]))
    if len(selected) == 1:
        selected.append(("Lowest margin", (rows["Pass"] or rows["Below threshold"])[0][2]))
    return selected


def render_examples(
    output: Path,
    receipts: dict[tuple[str, str], JsonDict],
    selection: JsonDict,
) -> list[JsonDict]:
    """输出三张确认组对照图，标记样本选择规则与两教师对应的局部响应。

    Args:
        output: 存放对照 PNG 的探针输出目录。
        receipts: 已配对的探针回执。
        selection: 在旧组冻结的教师层与确认结果。

    Raises:
        ValueError/OSError: 本地生成的对照图与推理时输入不同，或 I/O 意外失败。

    Results:
        list: 每张图的文件名、样本和选例类别。

    副作用:
        将三张包含验证头像局部的 PNG 保存到本地忽略目录。
    """
    config = read_json(PROBE_CONFIG)
    items, _ = cohort_items(config, "confirmation")
    by_id = {item["sample_id"]: item for item in items}
    clip = {row["sample_id"]: row for row in receipts["confirmation", "clip"]["rows"]}
    candidate = selection["legacy_candidate"]
    name, layer = candidate["teacher"], candidate["layer"]
    candidate_label = f"{name} layer {layer}"
    outputs = []
    for index, region in enumerate(REGIONS):
        records = example_rows(receipts["confirmation", name], layer, region)
        panel, font = 218, ImageFont.load_default(size=16)
        width = 4 * panel + 48
        canvas = Image.new("RGB", (width, 105 + len(records) * (panel + 95)), "#f5f2ec")
        draw = ImageDraw.Draw(canvas)
        ink = "#243443"
        draw.text(
            (24, 20),
            f"{REGION_LABELS[region]}  |  Confirmation cohort",
            fill=ink,
            font=ImageFont.load_default(size=23),
        )
        draw.text(
            (24, 52),
            "Geometry/color = local cosine-response ratio. Local/distant >= 1.5.",
            fill=ink,
            font=font,
        )
        labels = ("Original", "Geometry", "Resampling", "Matched color")
        for column, label in enumerate(labels):
            draw.text((24 + panel * column, 81), label, fill=ink, font=font)
        examples = []
        for row_index, (label, row) in enumerate(records):
            sample_id = row["sample_id"]
            item = by_id[sample_id]
            inputs, _ = make_inputs(config, item)
            if [sha256(image.tobytes()).hexdigest() for image in inputs] != row["variants_sha256"]:
                raise ValueError(f"Plot input differs from frozen probe: {sample_id}")
            y = 105 + row_index * (panel + 95)
            start = 1 + 3 * index
            cx, cy = item["regions"][region]["center"]
            rx, ry = item["regions"][region]["radius"]
            r = max(26, int(2.15 * max(rx, ry)))
            left, top = (
                max(0, min(256 - 2 * r, round(cx) - r)),
                max(0, min(256 - 2 * r, round(cy) - r)),
            )
            for column, image_index in enumerate((0, start, start + 1, start + 2)):
                crop = inputs[image_index].crop((left, top, left + 2 * r, top + 2 * r))
                canvas.paste(
                    crop.resize((panel - 8, panel - 8), Image.Resampling.BICUBIC),
                    (24 + panel * column, y),
                )
            clip_score = clip[sample_id]["scores"]["24"][region]
            score = row["scores"][str(layer)][region]
            draw.text(
                (24, y + panel),
                f"{sample_id}  |  {row['stratum']}  |  {label}",
                fill=ink,
                font=font,
            )
            for line, (title, values) in enumerate(
                (("CLIP layer 24", clip_score), (candidate_label, score))
            ):
                geometry_color = values["geometry_vs_photometric_ratio"]
                locality = values["roi_vs_exterior_ratio"]
                line_text = (
                    f"{title}: geometry/color {geometry_color:.2f}x, local/distant {locality:.2f}x"
                )
                draw.text((24, y + panel + 20 * (line + 1)), line_text, fill=ink, font=font)
            examples.append({"sample_id": sample_id, "label": label, "stratum": row["stratum"]})
        filename = f"comparison_{region}.png"
        canvas.save(output / filename)
        outputs.append({"region": region, "file": filename, "examples": examples})
    return outputs


def main() -> None:
    """运行教师对比报告，保存可读对照图、统计长表和选层证据。

    副作用:
        在探针目录写入 summary.csv、summary.json 与三张对照图。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    receipts = load_receipts(args.output)
    stats = aggregate(receipts)
    selection = choose_candidate(stats)
    examples = render_examples(args.output, receipts, selection)
    with (args.output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)
    bundle = {"statistics": stats, "selection": selection, "figures": examples}
    (args.output / "summary.json").write_text(json.dumps(bundle, indent=2) + "\n")
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()
