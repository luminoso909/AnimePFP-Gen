# AnimePFP-Gen · 轻量动漫头像生成

AnimePFP-Gen 根据英文标签生成 **256 × 256 动漫头像**。项目用单张 GPU 从头训练了三种 Latent DiT，在相同标签和初始噪声下，比较模型架构、图像分块和视觉监督对五官、虹膜与眼色的影响。

[GitHub](https://github.com/luminoso909/AnimePFP-Gen) · [结题报告](reports/结题报告.md) · [HTML 阅读版](reports/结题报告.html) · [本地生成器](docs/工程/本地头像生成器.md) · [实验记录](reports/证据/实验记录.md) · [学习路线](docs/文档导航.md)

**分块变细后，两种架构都生成了更多可用头像。** 在此基础上，从训练第一步加入 DINOv2 监督，B2 在独立对照中多生成了 23 张可用头像。鼻口改善最明显，虹膜清晰度和单属性控制仍是主要局限。

下图取正式题库的前四题。每行固定标签和初噪，从左到右依次是 B2 大分块、B2 小分块、B2 小分块加全程 REPA。第一行可以观察眼睛和脸廓，第三行可以看到加入监督后仍会失败的样本。

<img src="reports/配图/first_four.png" alt="四道连续题的同噪生成结果。每行从左到右为 Uniform patch2、Uniform patch1、REPA patch1" width="600">

## **一、在本机生成头像**

已有项目环境和模型的 Mac 用户可以双击 [start.command](start.command)。首次从源码运行时，在仓库根目录用 Python 3.12 和 uv 安装依赖并启动页面。

```bash
uv sync --locked --extra latent --extra conditioning
.venv/bin/animepfp-gen studio --open
```

命令行入口为 `animepfp-gen`。已有脚本仍可用 `minigen` 命令和 `import minigen`。

**生成需要三份本地模型文件**，分别是 AnimePFP-Gen 的 `.pt` 检查点、[CLIP 文本塔与词表](configs/models/clip_text.json)和 [SDXL VAE](configs/models/sdxl_vae.json)。权重需另行准备。默认归档目录为 `~/projects/assets/AnimePFP-Gen`，也可用 `ANIMEPFP_GEN_ARCHIVE` 指定归档根目录。页面会尝试识别本机归档，也可以手动填写路径。全程 REPA 的视觉教师只在训练时使用。

1. 输入英文标签，例如 `one girl, portrait, green eyes, blonde hair, blush`。
2. 选择 **B2 50M patch1 Uniform 30k EMA**，使用 **Euler 40 步、CFG 3、初噪倍率 1**。想比较全程 REPA 时，固定种子并切换检查点。
3. 选择输出目录，点击「生成头像」。默认写入 `~/Pictures/AnimePFP-Gen`，每次生成单独保存 PNG 和包含参数、权重身份及种子的 `generation.json`。

## **二、哪些改动提升了画质**

正式评测使用 **208 道题**。80 条常规标签各生成一张图，24 对单属性换词各生成两张图，整套题分别用两组固定初噪运行。因此每个模型有 256 张图。AI 视觉评审匿名打分，锁分后揭示模型身份。下表的两轮对照都使用 30k EMA、Euler 40 和 CFG 3。

| 同轮比较 | 可用头像（共 256 张） | 可用率变化 | 虹膜可辨（共 152 张） |
| --- | ---: | ---: | ---: |
| B1 50M，patch2 → patch1 | 39 → 83 | +17.2 个百分点 | 90 → 116 |
| B2 50M，patch2 → patch1 | 50 → 88 | +14.8 个百分点 | 104 → 113 |
| B2 50M patch1，Uniform → 全程 REPA | 47 → 70 | +9.0 个百分点 | 102 → 100 |

箭头左侧是对照组，右侧是改动组。前两行来自架构评测，末行来自独立的 REPA 评测。同一批 B2 小分块基线图在两轮中分别有 88 张和 47 张通过，说明评审尺度有波动。各行增幅只在本轮内解释。

- **分块的收益和代价。** 将潜空间分块从 2×2 缩到 1×1，图像 token 从 256 增至 1,024。两个初噪下，B1 和 B2 的可用头像都增加了。B2 生成同样 256 张图的实测耗时从 53.90 秒增至 134.51 秒。
- **模型怎么选。** 保留 B2 patch1 Uniform 作为复现实验的默认基线。相同分块下，B1 比 B2 多 3 张可辨虹膜、3 张正确眼色。优先考虑整脸完整度时，可以试 B2 全程 REPA。
- **为什么虹膜要单独看。** 全程 REPA 在两组初噪下分别多了 17 张和 6 张可用头像，但可辨虹膜分别少 5 张、多 3 张。要求换词前后都画对且保留其他属性时，通过数从 8/48 降至 6/48。
- **其他消融。** 提高中段时间采样比例、五官区域加权和末段 CLIP 对齐均未达到相应的改进门槛。另用 16 条开发标签比较 Euler 40、Heun 20 和四档 CFG，保留 Euler 40、CFG 3 作为默认设置。

这批题曾多次用于选型。结果反映当前数据、固定初噪与匿名 AI 评审下的配对差异，独立人工复评和多次重训仍待验证。[评分规则](reports/证据/评分规则.md) · [评测流程](docs/工程/动漫头像评测.md)

## **三、模型和训练配置**

清洗、校正方向并去重后保留 **36,547 张头像**。近重复图按组划分，训练集 32,892 张，验证集 3,655 张。冻结 SDXL VAE 和 CLIP ViT-B/32 文本塔，预先缓存图像潜变量和逐词元文本特征。生成主干通过 Flow Matching 学习从噪声到头像潜变量的速度场。

| 主干 | 图文怎样交互 | 实验规格 |
| --- | --- | --- |
| B0 | 图像自注意力后，通过交叉注意力读取文本 | 30M，patch2 |
| B1 | 图像与文本拼接后进入单流 Transformer | 30M patch2、50M patch2、50M patch1 |
| B2 | 前段用双流联合注意力，后段合并为单流 | 与 B1 配对的三种规格 |

六组 B1/B2 对照各训练 30,000 步，累计约 58.37 个等价 epoch。使用 BF16、AdamW、500 步预热和余弦退火，峰值学习率为 `1e-4`，有效批量通常为 64，条件丢弃率为 0.10，EMA 衰减为 0.99。

主模型 B2 patch1 有 **48,672,004** 个主干参数，包含 5 个双流块和 8 个单流块。全程 REPA 在此基础上用 DINOv2-B/14 第 12 层特征监督训练，对齐损失权重为 0.10。额外的 443,520 个投影头参数只参与训练。

[主干实现](src/minigen/models/) · [六组训练配方](configs/training/anime_six_30k/) · [训练与评测脚本](scripts/README.md) · [采样器](src/minigen/samplers/flow.py)

## **四、按问题查阅结题材料**

| 想了解什么 | 阅读入口 |
| --- | --- |
| 训练误差怎样变化，验证误差和成图是否一致 | [结题报告第 3–5 章](reports/结题报告.md#models) · [六组训练曲线](reports/配图/训练曲线/02_六组基线.png) |
| 10k、20k、30k 分别画成什么样 | [第 6 章](reports/结题报告.md#architecture) · [同噪训练进度](reports/配图/anime_b2_milestones.png) |
| 全程 REPA 改善了哪些脸，哪些反而退步 | [第 7 章](reports/结题报告.md#repa) · [配对样图](reports/配图/repa_pairs.png) · [损失分量](reports/配图/训练曲线/03_REPA分量.png) |
| 时间采样、局部加权、CFG 和求解器怎么比较 | [第 8–10 章](reports/结题报告.md#ablations) · [实验记录](reports/证据/实验记录.md) |
| 从代码复查实验，或按课程学习原理 | [文档导航](docs/文档导航.md) · [工程配置](configs/README.md) · [测试](tests/) · [课程](docs/learning/课程导航.md) |

动漫头像阶段已结题。公开仓库提供源码、运行配置、测试、报告和精选对照图。训练数据、模型权重和完整逐步日志由本地归档保存。阅读 HTML 时请保留仓库目录结构。
