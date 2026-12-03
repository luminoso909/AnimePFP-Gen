## **一、动漫头像数据**

以下路径相对本目录。本目录只有说明随仓库分发。换机器时需自行准备有权使用的原始数据，并核对版本。

| 本地目录 | 内容和用途 |
| --- | --- |
| `raw/anime_faces_256/0f01ad9151f6d53f2ed7227d0a3d2373808f2abd/` | 固定版本的 puruchinera/anime-faces-256 |
| `processed/anime_faces_256/color_front_v1/` | 清洗后的图片、标签清单、逐图审核记录和统计 |
| `processed/anime_faces_256/b1_v1/` | 近重复分组后的清单和划分回执。B1、B2 共用这套划分 |

训练 32,892 张，验证 3,655 张。可查 [数据处理与复核记录](../reports/证据/实验记录.md) 和 [数据脚本](../scripts/README.md)。特征缓存、训练权重与生成图归 [实验产物](../artifacts/README.md)。正式评测还需原题库和固定初噪，单靠图片数量无法确认数据身份。

## **二、历史数据**

ArtBench 约定原始分片位于 `raw/artbench_pd_256/<revision>/data/`，处理结果位于 `processed/artbench_pd_256/v1/`。教学清单沿用 `manifests/`。这些是历史路径约定，实际文件可能只保留在原运行环境。详见 [数据规范](../docs/工程/数据规范.md)。旧绘画审计可用 `git show 85ee8b3:reports/v2/data/artbench_audit.md` 查阅。
