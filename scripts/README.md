## **一、动漫头像实验脚本**

按数据流阅读。每行从左到右列出执行入口和对应产物。多个脚本读取实验当时的固定路径、题库或源码快照，复用前先核对 [配置](../configs/README.md) 和 [本地资产](../artifacts/README.md)。

| 阶段 | 入口 | 需要核对什么 |
| --- | --- | --- |
| 划分和缓存 | [近重复分组](prepare_anime_faces_split.py) · [VAE 与文本缓存](cache_anime_faces.py) | 从清洗完成的图片和标签开始，核对样本 ID、组和版本 |
| 主实验 | [六组训练](train_anime_six.py) · [训练汇总](report_anime_six_training.py) | 同一划分和日程，按架构、规模和分块分开记录 |
| 固定题库 | [生成](generate_anime_four_benchmark.py) · [四模型评审](evaluate_anime_four_benchmark.py) | 核对题库、初噪、EMA 和采样配置，匿名评分锁定后再解盲 |
| 消融 | [时间与末段对齐](evaluate_anime_p1_time_repa.py) · [引导强度](evaluate_anime_b2_p1_cfg5.py) | 记录对照组、起始步数和评分轮次 |
| 本地采样补充 | [Mac MPS 入口](sample_anime_repa_grid.py) · [采样结果](../reports/结题报告.md) | 两种积分器和四档 CFG；使用 --archive 指定另行备好的实验归档。初次重建初噪需 clang++ 和 Rosetta。 |
| 新版 REPA | [教师探针](probe_anime_repa_teachers_v2.py) · [教师缓存](cache_anime_repa_dinov2.py) · [训练](train_anime_b2_p1_repa_zero.py) · [配对评审](evaluate_anime_b2_p1_repa_zero.py) | DINOv2 第 12 层、从第一步监督、权重 0.10。部署只需生成主干与原有冻结组件 |

`run_*_autodl.sh` 是对应实验的云端调度脚本。部分脚本依赖原机目录、环境和历史产物，另有监视、导出和关机工具。阅读报告无需执行。启动前检查脚本模式、资源、输出位置和实例操作。

## **二、通用代码和历史实验**

- 公共模型、缓存接口、训练引擎与采样器见 [核心库](../src/minigen/)。专用实验另有自己的题库和评分路径。
- 早期教学检查、绘画准备和通用 Benchmark 仍按原实验保留。[课程导航](../docs/learning/课程导航.md) · [历史报告](../reports/README.md)
