## **一、动漫头像结题配置**

| 要复查的实验 | 入口 | 关键设置 |
| --- | --- | --- |
| 主模型 | [B2 训练](training/anime_six_30k/b2_50m_p1.json) · [网络](training/anime_six_30k/model_b2_50m_p1.json) | 宽度 384，分块 1×1，30k 步，EMA 0.99 |
| 架构与分块 | [六组配方](training/anime_six_30k/) | B1、B2 各三组，保持训练步数和有效批量一致 |
| 新版 REPA | [对照与门槛](evaluation/anime_b2_p1_repa_zero.json) · [训练实现](../scripts/train_anime_b2_p1_repa_zero.py) | 训练时加入 DINOv2 第 12 层监督，系数 0.10。评测使用固定初噪和同轮基线 |

冻结组件见 [SDXL VAE](models/sdxl_vae.json) 和 [CLIP 文本塔](models/clip_text.json)。复核评测时对照 [四模型配置](benchmark/anime_faces_v1_four_50m_30k.json)、[评分规则](../reports/证据/评分规则.md) 和 [实验记录](../reports/证据/实验记录.md)。

配置中的路径以实验根目录为基准。原始图片、完整题库、权重和运行结果需另备，详见 [脚本导航](../scripts/README.md) 与 [本地资产](../artifacts/README.md)。恢复旧训练还需匹配源码、数据和优化器状态。

## **二、额外输入**

配置记录实验使用的相对路径。逐图探针标注、原始题库和历史运行凭据未发布。依赖 `configs/legacy/` 的早期流程需自行提供原始冻结文件。
