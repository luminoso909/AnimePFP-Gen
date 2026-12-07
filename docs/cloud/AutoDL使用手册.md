## **一、先决定需要哪种环境**

AnimePFP-Gen 动漫头像阶段已结题。只看实验结论、对照图和评分，直接打开 [结题报告](../../reports/结题报告.md) 和 [实验记录](../../reports/证据/实验记录.md)，无需开机。本页合并原来的无卡准备、执行清单、操作手册、逐项验收和任务清单。以下命令供将来获准重启时使用。

| 目的 | 在哪里做 | 完成标志 |
| --- | --- | --- |
| 改代码、查报告、接收备份 | Mac | 版本、文件和校验值明确 |
| 配环境、核对数据、回读缓存、打分 | AutoDL 无卡 | 依赖、数据身份和所需文件通过检查 |
| 正式训练、CUDA 采样 | AutoDL 单卡 | 权重和采样回执完整，实际步数达到目标 |
| 结束任务 | Mac 与 AutoDL 控制台 | 本地备份校验通过，按授权确认实例状态 |

SSH 别名为 `autodl`，数据盘项目根为 `/root/autodl-tmp/minigen`。代码优先在 Mac 修改，用 rsync 同步。Python 测试、训练和评测在远端执行。公开权重与数据在远端下载，不从 Mac 上传大权重、数据集或虚拟环境，不在 AutoDL 登录 Codex。收费运行、关机和释放实例分别按当次授权处理。

## **二、连接、同步与环境**

### **1. 在 Mac 仓库根目录核对目标**

```bash
git status --short
git rev-parse HEAD
ssh autodl 'hostname && date && df -h /root/autodl-tmp && free -h'
```

记录提交和本地未提交改动。若远端已有训练目录，先确认正在使用的源码和输出位置。严格恢复依赖原源码快照，不能用新代码覆盖。新实验可在项目目录下另建独立工作区，按相同相对路径准备数据和配置。

以下示例同步已纳入 Git 的工程文件和评分规则。先预览，确认没有覆盖运行中的文件，再去掉 `--dry-run` 重复执行。新文件尚未纳入 Git 时，需单独列入同步范围。完整题库和原始回执另行核对。

```bash
remote=/root/autodl-tmp/minigen
ssh autodl "mkdir -p '$remote'"
git ls-files -z -- src scripts configs tests pyproject.toml uv.lock uv.toml \
  .python-version README.md reports/证据/评分规则.md |
  rsync -a --dry-run --itemize-changes --from0 --files-from=- ./ "autodl:$remote/"
```

默认不删除远端多余文件。若需精确复现，使用干净工作区并核对实际文件哈希。上述同步范围用于头像工程，运行早期课程测试还需对应课件和教学源码。

### **2. 登录远端，选择解释器**

以下命令在 SSH 会话中执行，直到备份一节。示例使用 Python 3.12 和 uv 新建环境。已配置的历史环境先确认解释器、PyTorch 和 CUDA，再决定是否需要新建，避免覆盖旧环境。

```bash
cd /root/autodl-tmp/minigen
uv sync --locked --extra evaluation --extra latent
export PYTHONPATH="$PWD/src:$PWD/scripts"
.venv/bin/python -m minigen doctor --device cpu --json
.venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_hybrid_image_tokens.py tests/test_anime_four_benchmark.py
```

这两组测试使用合成输入，只检查工程行为。无卡时若磁盘或内存较小，先检查依赖下载体积，减少 CPU 线程和批量。旧实例曾使用 `.venv-cpu`，部分云端包装脚本还固定读取 `/root/miniconda3/bin/python` 和旧源码目录。新机器优先核对 [脚本说明](../../scripts/README.md)，不要假设包装脚本能直接复用。

## **三、数据、冻结组件与缓存**

按下表从上往下检查。左列是训练所需材料，右列给出相对项目根的实际位置和判断依据。

| 材料 | 路径与验收 |
| --- | --- |
| 清洗头像和英文标签 | `data/processed/anime_faces_256/color_front_v1/`。需准备图像和对应清洗清单，原始公开分片还不能直接替代 |
| 分组划分 | `data/processed/anime_faces_256/b1_v1/`。训练 32,892 张、验证 3,655 张，核对 分组回执（本地） 和清单哈希 |
| 冻结组件 | 按 [SDXL VAE](../../configs/models/sdxl_vae.json) 和 [CLIP 文本塔](../../configs/models/clip_text.json) 的版本、路径和哈希准备模型与分词器 |
| 头像缓存 | `artifacts/cache/anime_faces_256/b1_v1/`。六组训练共用，包含潜变量、逐位置文本特征、掩码和空条件 |
| 新版 REPA 额外输入 | [DINOv2 教师缓存](../../scripts/cache_anime_repa_dinov2.py) 使用第 12 层，训练特征约 27.1 GiB。常规基线和已训练模型的推理均可省去教师 |

已有缓存先回读。只有在相应新目录尚未建立、上游材料齐全且已获准时，才执行注释中的划分或构建命令。历史恢复优先取回原始版本。重新编码后应核对新身份，不能仅凭样本数认定与原实验相同。

```bash
cache=artifacts/cache/anime_faces_256/b1_v1
# .venv/bin/python scripts/prepare_anime_faces_split.py
# .venv/bin/python scripts/cache_anime_faces.py --output "$cache" --device cpu
.venv/bin/python scripts/cache_anime_faces.py --output "$cache" --verify-only
.venv/bin/python scripts/train_anime_six.py check --arm b2_50m_p1 --device cpu
```

最后一条用真实缓存做一次前向。核对 `status=passed`、`optimizer_updates=0`、输出形状与有限损失。CPU 检查可以提前发现缺失文件或维度错误，CUDA 精度和显存仍须在目标卡确认。

## **四、单卡训练、监视和恢复**

### **1. 切卡后重新连接并核对资源**

重新进入远端工作目录并设置第二节的 `PYTHONPATH`。核对实例、显存占用、磁盘、授权的步数和预算。预留编号快照、滚动快照、临时写入和采样输出空间。项目采用单卡训练，多组同卡并发时分别核算吞吐和总显存。

```bash
nvidia-smi
df -h .
.venv/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.is_bf16_supported())'
.venv/bin/python scripts/train_anime_six.py check --arm b2_50m_p1 --device cuda
```

若无卡、驱动不匹配或 BF16 不可用，先处理环境问题。不要静默改精度后继续与历史结果混评。

### **2. 以 B2 50M patch1 Uniform 为例**

[训练配置](../../configs/training/anime_six_30k/b2_50m_p1.json) 固定种子 42、微批 8、累积 8 次、EMA 0.99、30,000 步。每 1,000 步验证并更新滚动检查点，另保留 12 个指定步数的快照。入口校验固定路径，独立重跑要使用独立工作区，避免写入历史输出。

获准开跑后可在远端 tmux 会话里执行。新训与恢复二选一。恢复前核对最后完整快照、训练日程、源码、数据、优化器和随机状态。

```bash
arm=b2_50m_p1
run="artifacts/runs/anime_faces_256/six_30k_v1/$arm"

# 新训
.venv/bin/python -u scripts/train_anime_six.py train --arm "$arm"

# 中断后恢复时，改用下一行
# .venv/bin/python -u scripts/train_anime_six.py train --arm "$arm" --resume "$run/last.pt"
```

另开 SSH 会话，进入同一工作目录并重新设置 `arm` 和 `run`。用 `tail -n 3 "$run/metrics.jsonl"` 查看更新，用 `ls -lh "$run"` 核对最近完整快照。结束时看 `result.json` 的 `status=completed` 和 `step=30000`。SSH 断开后先检查原进程，避免重复启动。磁盘不足时保留有效快照和故障日志，先扩容或按授权归档。

### **3. 新版 REPA 和历史配方**

新版从第一次更新起加入权重 0.10 的对齐损失，先核对教师缓存，再检查主干梯度及与 Uniform 的配对。见 [训练入口](../../scripts/train_anime_b2_p1_repa_zero.py) 和 [原机调度脚本](../../scripts/run_anime_b2_p1_repa_zero_autodl.sh)。原机脚本的 `run` 可连续构建缓存、训练、验收、生成和制作盲评页，可能产生费用。阶段记录在 `artifacts/exports/anime-faces-b1/b2_p1_repa_zero/phase.tsv`。

## **五、采样与验收**

1. **先核对输入。** 依照 [头像评测指南](../工程/动漫头像评测.md) 恢复原题库、排除清单、冻结源码、权重和训练回执。四模型入口的 `preflight` 可用 CPU 检查，`generate` 需要 CUDA。若缺历史权重或源码不匹配，保留失败原因。新训练结果单独登记。
2. **固定对照条件。** 正式比较使用 EMA、Euler 40、CFG 3 和初噪种子 `2026111401`、`2026111402`。80 条常规标签加 24 对换词，每个模型生成 256 张图，共用 208 道题。按文件数量、身份和回执核对，开发样图另计。
3. **先锁分再解盲。** 按 [评分规则](../../reports/证据/评分规则.md) 记录匿名判定，保存评分文件及哈希后再打开身份映射。记录评审来源，分别汇总头像可用、虹膜可辨、眼色和严格换词。分开报告两个种子的同轮差值。通用 `minigen evaluate` 只计算 Flow 误差。
4. **留存可复查结果。** 保存配置、源码版本、数据与权重哈希、日志、锁分和解盲记录、代表图、失败样本、实际用时及可核实费用。缺项单列，不能用进程退出或损失下降代替质量验收。

## **六、回传、复核和关机**

回到 Mac 仓库根目录。以下示例下载一个完整快照到新建的临时备份目录，并将本地哈希与远端逐字节计算的 SHA-256 对照。其余检查点和评测材料按同样原则保存。

```bash
run=artifacts/runs/anime_faces_256/six_30k_v1/b2_50m_p1
file=step_030000.pt
mkdir -p artifacts/exports
backup=$(mktemp -d artifacts/exports/backup.XXXXXX)
ssh autodl "cd /root/autodl-tmp/minigen/$run && sha256sum '$file'" > "$backup/SHA256SUMS" &&
rsync -at --partial "autodl:/root/autodl-tmp/minigen/$run/$file" "$backup/" &&
(cd "$backup" && shasum -a 256 -c SHA256SUMS)
```

看到 `OK` 后按 [备份说明](../../artifacts/README.md) 归档。哈希一致说明传输完整，精确恢复还需验证运行状态。校验失败时保留远端原件并重传。确认没有其他运行任务且回传完成，再按授权关闭对应实例，并在控制台确认状态。关机和释放实例分开处理，重要数据另存到实例之外。

## **七、早期 ArtBench 资料**

早期绘画实验完成三组 10k 训练，候选题库、人工校准和正式评测有各自的历史状态。复查时看 [旧配置的现用路径](../../configs/README.md)，不要把旧清单中的预算、机器资源或审批视作当前授权。历史预登记和严格恢复仍需当时的版本。
