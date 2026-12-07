## **阅读入口**

> 早期阶段报告已从当前目录移除。查阅旧记录可用 `git show 85ee8b3:原路径`，将「原路径」换成以 `reports/` 开头的文件路径。

共 11 篇原文。先读 DDPM、VAE 和 LDM 理解潜空间生成，再读 DiT、CFG、CLIP 和流匹配。若只关心最终实验，建议从 [REPA 原文](Representation%20Alignment%20for%20Generation%20-%20Training%20Diffusion%20Transformers%20Is%20Easier%20Than%20You%20Think.pdf)、[课程导航](../learning/课程导航.md) 和 [最终对照](../../reports/证据/实验记录.md) 入手。DDPM 另有 [第二章笔记](DDPM%20Chapter%202%20Notes.md)。

PDF 以英文原题命名，标题中的冒号在文件名里写作短横线。固定版本、作者、校验值和来源见 [清单](manifest.json)。下方阅读卡按各阶段编写时的任务顺序排列。

## **一、S1 两周核心论文**

固定版本核验与下载日期：2026-10-24。原文为第三方论文，保留作者与 arXiv 来源，不标作项目原创。文件大小、SHA-256、页数、作者和固定版本见 [manifest.json](manifest.json)；三个 PDF 已逐页解析，身份按首页标题核对。

| 阅读层次 | 本地论文 | 原始来源与版本 | 读哪里 |
| --- | --- | --- | --- |
| 第一周主读，第二周复习 | [DDPM](Denoising%20Diffusion%20Probabilistic%20Models.pdf)，25 页 | [Ho 等，2020，2006.11239v2](https://arxiv.org/abs/2006.11239v2) | 第 2–3 节，算法 1/2；附录推导按需回看 |
| 第二周主读 | [Auto-Encoding Variational Bayes](Auto-Encoding%20Variational%20Bayes.pdf)，14 页 | [Kingma、Welling，2013，1312.6114v11](https://arxiv.org/abs/1312.6114v11) | 第 2–3 节、附录 B/C；v11 为 2022 年修订版本，不能把修订年份当首次提出年份 |
| 第二周桥梁选读 | [Latent Diffusion Models](High-Resolution%20Image%20Synthesis%20with%20Latent%20Diffusion%20Models.pdf)，45 页 | [Rombach 等，CVPR 2022，2112.10752v2](https://arxiv.org/abs/2112.10752v2) | 图 1、第 3.1–3.2 节、第 4.1 节；本周不要求读完附录或复现 |

## **二、边读边做：三张阅读卡**

### **1. DDPM：训练目标怎样对应反向生成**

问题：怎样学习多步生成过程。关键连接：固定前向链、可计算后验、噪声参数化和变分训练。你需要把公式对应到加噪、预测噪声和反向一步，解释为什么训练可以随机抽一个时间而不展开整条链。

证据入口：[第一周 Notebook](../learning/S1_第1周_DDPM原理与MNIST实验.ipynb) 与 第一周实验（`reports/stage1/week1.md`）。局限：论文的大规模结果与本项目 MNIST 短训不同；DDPM 简化 MSE 不能与 VAE 重建 BCE 比原始数值。

### **2. VAE：近似后验与可微采样为什么一起出现**

问题：潜变量积分与后验难算。关键改动：使用可训练近似后验，把采样改写为独立噪声上的确定变换。你需要独立推导 ELBO 与高斯 KL，分清损失里的先验 KL 和下界差距里的真实后验 KL。

证据入口：[第二周 Notebook](../learning/S1_第2周_VAE原理与潜空间实验.ipynb) 与 [个人核心练习](../learning/课程导航.md)。局限：灰度 BCE 是本项目的代理目标，低重建误差不证明先验采样质量。

### **3. LDM：压缩为什么既省计算，也可能丢能力**

问题：像素扩散计算成本高。关键设计：先学可重建的压缩表示，再在潜空间做扩散。你需要画出编码、潜变量去噪和解码路径，说明压缩率、细节保留与计算成本怎样相互约束。

证据入口：本周 Notebook 第十一章。下一阶段才运行冻结 Autoencoder 的属性保留验证；本周没有使用其权重或复现论文。MNIST MLP VAE 与现代空间 Autoencoder 的目标、结构和表示维度不同。

## **三、第三周主读：DiT 与潜空间桥梁**

2026-10-28 复核前面三篇论文哈希，复用已有文件；新增 [DiT 固定 v2 PDF](Scalable%20Diffusion%20Models%20with%20Transformers.pdf)，25 页，首次提交于 2022 年、v2 修订于 2023 年。全部 PDF 经逐页解析、首页身份、字节数和 SHA-256 核验；第三方论文不标为项目原创。

| 论文与层次 | 带着什么问题读 | 对应实现 |
| --- | --- | --- |
| DDPM，第一周主读、本周复习 | 第 2–3 节、算法 1/2：潜变量替代像素后，噪声目标为什么仍适用 | 第三周 Notebook 第七章 |
| VAE，第二周主读、本周复习 | 第 2–3 节、附录 B/C：均值编码和采样有何区别，为何经验统计不一定标准化 | 第四章 |
| LDM，本周主读 | 图 1、第 3.1–3.2 节、第 4.1 节：压缩、生成和条件组件的职责是什么 | 第二、四、五章 |
| [DiT v2](https://arxiv.org/abs/2212.09748v2)，本周主读 | 第 3 节、图 3、附录 A：patch、调制、门控和零输出头怎样连接 | 第八至十一章，L03 |

DiT 阅读卡：问题是能否让 Transformer 成为可扩展的扩散主干；改动是潜变量 patch token 与条件调制，比较不同 Block 和规模。论文的 ImageNet 类别条件结果是其证据；本项目的无类别、单噪声输出教学模型不是该结果的复现。你需解释计算规模、数据、训练资源变化时不能直接照搬论文质量结论。

[官方结构参考](https://github.com/facebookresearch/DiT/blob/main/models.py) 已归档，只用于算法对照；本项目以公式独立编写教学实现，未复制其环境或预训练权重。

## **四、第四周：把论文连接到可复查的训练与生成闭环**

2026-10-30 核验：前面四篇固定版本 PDF 全部匹配原有 SHA-256、字节数与页数，逐页文本解析和首页标题核对通过，直接复用。第一周需要的 DDPM 已在本目录，不重复下载；`ddpm/` 中的个人阅读笔记保持原样。

本周新增 [DDIM 固定 v4 PDF](Denoising%20Diffusion%20Implicit%20Models.pdf)，22 页、10,857,218 字节。[arXiv 固定版本](https://arxiv.org/abs/2010.02502v4) 首次提交于 2020 年，发表于 ICLR 2021，v4 修订于 2022-10-05；三种年份不混用。下载记录和核验结果见 第四周论文记录（`reports/stage2/week4_papers.json`）。新 PDF 全页文本解析，另实际渲染抽查首页与第 5 页采样公式，未声称逐页视觉检查。

### **1. 阅读顺序、问题与代码映射**

结合 [第四周 Notebook](../learning/S2_第4周_潜空间扩散训练与采样.ipynb) 阅读：图像经过冻结编码器得到潜变量；训练用随机时间和噪声构造输入，让 DiT 预测噪声；生成从高斯噪声执行反向链，再经同一冻结解码器还原图像。前两周的公式可以复用，但图像、潜变量、噪声与模型输出不能混为同一个对象。

| 顺序与层次 | 读哪里 | 读完必须回答什么 | 第四周对应位置 |
| --- | --- | --- | --- |
| 1，DDPM 复习 | 第 2–3 节，式 (4)、(7)、(11)、(14)，算法 1/2；约 15–20 分钟 | 为什么每个 batch 可以重新抽时间和噪声？为什么代码索引 0 不是干净图像？为什么不能直接从原 DDPM 循环中删去一些步？ | `DDPMScheduler.add_noise/loss/step`、`train_latent_denoiser` 与 `sample_ddpm` |
| 2，LDM 主读 | 图 3，第 3.1–3.2 节，式 (2)；约 30–45 分钟 | 冻结表示与生成主干分别负责什么？均值编码为何能缓存？训练和生成的缩放、解码规则为什么必须相同？ | `FrozenVAE.encode/decode`；`docs/learning/src/minigen/data/latent.py` 的身份、构建缓存和读取接口 |
| 3，DiT 主读 | 第 3 节、图 3、附录 A；约 30–45 分钟 | 时间怎样作用于空间 token？为什么零输出头和零门控会形成分阶段的梯度？主干规模和训练成本怎样区分？ | 显式加载第三周 `dit_reference`，记录哈希；`docs/learning/src/minigen/training/latent.py` 连接随机监督训练，个人 L03 仍独立验收 |
| 4，VAE 定点复习 | 第 2–3 节、附录 B/C；约 15–20 分钟 | 后验均值与后验采样差在哪里？冻结预训练空间 VAE 为什么不等于完成了个人 VAE 作业？ | 缓存编码模式、表示身份与 L02 学习边界 |
| 5，DDIM 选读 | 第 4.1 节式 (12)、第 4.2 节、附录 C.1；第 5 节式 (16) 按需；约 20–30 分钟 | 采样子序列、噪声方差和更新式为何需要一起改变？确定性采样为何仍需要指定初始噪声？ | 本周采样原理与后续 S3/S4 的少步比较入口；阅读不表示实现已完成 |

前三项围绕“把已有模块连对”，不要求复现论文的大规模 ImageNet 结果。先完成数学、缓存身份和真实训练/采样证据，再考虑扩大模型或训练步数。VAE 个人代码、DiT 个人代码与教学参考的来源分别登记，不能因为 Notebook 能运行就自动勾选作业。

### **2. DDIM 阅读卡：少步生成为什么需要新更新规则**

**问题**：原始 DDPM 的相邻时间反向更新需要逐步执行，采样成本高。只让循环跳过若干索引，仍调用原来的一步公式，并不会自动得到正确的跨时间更新。

**机制**：DDIM 保持可复用的噪声预测训练目标，在选择的采样子序列上使用相应的更新规则。式 (12) 把一步结果分成干净值估计、沿当前噪声方向的项与随机项；第 4.2 节和附录 C.1 说明子序列的处理，第 5 节式 (16) 用参数 $\eta$ 控制随机项。论文中的 $\alpha_t$ 是累计信号系数，对应本项目 `alpha_bars[t]`，不能误读为本项目单步 `alphas[t]`。

**证据**：论文第 5 节在其数据和模型上比较不同子序列与随机性设置，展示质量、计算和一致性之间的取舍。那些结果是原论文证据，本项目需要独立测量；不把论文的加速倍数写成本机实测结果。

**限制**：确定性指固定模型与初始噪声后没有新的随机采样项，不表示所有随机种子输出相同，也不证明少步质量一定足够。改变求值次数、时间子序列和更新配方时，都应记录实际设置。

**与 AnimePFP-Gen 的联系**：第四周先建立可复查的潜空间训练与完整反向链，本周不实现或运行 DDIM 采样。DDIM 留作理解采样成本与后续少步实验的入口；后续是否实现、是否运行、最终样本是否完成反向链，须以对应实验记录为准。

## **五、S3 核心论文与阅读顺序**

本轮复核 DDPM、VAE、LDM、DiT、DDIM 的既有哈希，未重复下载第一周论文；新增六篇固定版本 PDF。完整身份、页数、体积与 SHA-256 已登记 manifest。下面三篇主读与三篇研究卡分开，控制阅读负担。

| 优先级 | 论文 | 读哪里、回答什么 | 对应项目 |
| --- | --- | --- | --- |
| 必读 | [CFG v1](Classifier-Free%20Diffusion%20Guidance.pdf) | 条件/无条件联合训练、组合式和算法；为什么本项目 scale=1 对应论文 w=0？ | S3 Notebook `cfg_reference`、L04、采样分支计数 |
| 定点读 | [CLIP v1](Learning%20Transferable%20Visual%20Models%20From%20Natural%20Language%20Supervision.pdf) | 第 2 节与训练图；对比学习优化什么，为何 pooled 相似度不等于属性真值？ | FrozenTextEncoder、token/mask、77 长度约定 |
| 必读预研 | [Flow Matching v2](Flow%20Matching%20for%20Generative%20Modeling.pdf) | 条件路径与边际场、条件回归目标、Gaussian 路径；独立端点线性插值为何不是求解全局 OT？ | S3 `flow_reference` 二维例子；S4 图像目标尚待做 |
| 一页卡 | [REPA v4](Representation%20Alignment%20for%20Generation%20-%20Training%20Diffusion%20Transformers%20Is%20Easier%20Than%20You%20Think.pdf) | 方法、表示分析与生成消融；教师监督哪一层，何时可能忽略图标细节？ | 研究卡（`reports/research/s3_research_cards.md`） |
| 一页卡 | [RAE v1](Diffusion%20Transformers%20with%20Representation%20Autoencoders.pdf) | 第 3–4 节、表 1/2；为什么高维表示不能直接沿用 VAE 配方？ | 表示瓶颈扩展入口，本期不替换 |
| 一页卡 | [MeanFlow v1](Mean%20Flows%20for%20One-step%20Generative%20Modeling.pdf) | 平均速度定义、与瞬时速度的关系、训练算法；为何 Euler 一步不等于 MeanFlow？ | 少步生成扩展入口，本期不训练 |

复习顺序：DDPM 的噪声参数化 → LDM 第 3.3 节条件注入 → DiT 时间/门控 → CFG → DDIM 跨步更新 → Flow 二维。论文中的实验数字不写成本项目实测；Notebook 的两种子短训与高斯玩具结果各自保留范围。

## **六、v2 阅读与源码入口**

S4-01 优先读已有的 [Flow Matching 固定版](Flow%20Matching%20for%20Generative%20Modeling.pdf)，结合 [v2 学习目录](../learning/课程导航.md) 中的 ODE、Euler/Heun 与 NFE 练习。后续 Plain、Single-Stream、Hybrid 和计算预算对照的候选论文及源码见 [设计沿革](../工程/设计沿革.md)。
