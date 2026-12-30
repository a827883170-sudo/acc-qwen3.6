### [LVBench · 长视频记忆的检索与压缩（2026-12-22）](reports/lvbench-memory-2026-12-22.html)

下载 HTML 后可离线查看 103 个视频、846 道题的 W11/W90 对照与实验 A。可切换回答预算、演示自适应换入决策、导出实测 CSV 或打印。新架构与实验 B 的待验证目标单独列出。

### [流式视频的长期记忆 · 阶段研究报告（2026-12-17）](reports/video-memory-2026-12-17.html)

下载单文件 HTML 后可离线阅读。切换 KV 预算，比较 66 与 182 token/帧的容量，查看 DeltaS 和事件换入在 StreamingBench 与 OVO-S 上的准确率、查询成本和证据覆盖。含两套纯文本对照、LVBench 双向置换的验证进度、三档窗口 CSV 导出和打印版。

### [流式视频的长期记忆 · 实验报告（2026-12-16）](reports/streaming-memory-2026-12-16.html)

汇总 Qwen3.5-4B 在单张 RTX 3090 上的 Spool、DeltaS 与历史 KV 换入实验。下载 HTML 后用浏览器打开，可切换 OVO-S 的 11、44、90 帧窗口，导出七种方法的对照数据，也可查看 StreamingBench 结果和复现命令。

## 1. 服务器环境（实测）

| 项 | 值 |
|---|---|
| 操作系统 | Ubuntu **20.04.6 LTS** (Focal) |
| 内核 | `5.4.0-216-generic` |
| CPU | 2× Intel Xeon Gold 6248R @ 3.00 GHz，**96 线程** |
| 内存 | **754 GiB**（可用约 710 GiB） |
| GPU | **8 × NVIDIA GeForce RTX 3090（24,576 MiB 各）** |
| 系统 CUDA 工具链 | nvcc 12.6（V12.6.77）；PyTorch 自带 cu124 运行时 |
| Shell | bash，conda 24.5.0 |

## 2. Conda 环境

| 项 | 值 |
|---|---|
| 环境名 | **`qwen35-tf-fla`** |
| 路径 | `/home/huangboran/anaconda3/envs/qwen35-tf-fla` |
| 解释器 | `/home/huangboran/anaconda3/envs/qwen35-tf-fla/bin/python` |
| Python | **3.11.18** |
| 体积 | 6.2 GB |
| 包数 | 102（conda 视角）/ 74（pip 视角） |

### 激活

```bash
source /home/huangboran/anaconda3/etc/profile.d/conda.sh
conda activate qwen35-tf-fla
```
### 关键版本

| 包 | 版本 |
|---|---|
| **torch** | **2.6.0**（+cu124） |
| **transformers** | **5.17.0** |
| **flash-linear-attention** (`fla`) | **0.3.0** |
| **causal-conv1d** | **1.7.0** |
| triton | 3.2.0 |
| numpy | 2.4.6 |
| tokenizers | 0.23.3 |
| safetensors | 0.8.0 |
| huggingface-hub | 1.33.0 |
| einops | 0.8.2 |
| pillow | 13.0.0 |
| regex | 2026.11.30 
完整快照见 [`conda_list.txt`](conda_list.txt)

## 3. 模型与数据

| 项 | 路径 |
|---|---|
| 模型 | `/home/huangboran/HERMES/models/Qwen3.5-4B`（8.8 GB，bf16） |
| 数据集 | `/home/huangboran/jiasu/StreamingBench`（190 GB） |
| 标注 CSV | `.../StreamingBench/annotations/Real_Time_Visual_Understanding.csv` |
| 视频 | `.../StreamingBench/Real_Time_Visual_Understanding/sample_<N>/video.mp4` |

### Qwen3.5-4B 架构（实测自 `config.json`）

```
num_hidden_layers      32
layer_types            linear_attention × 24 (GDN)  +  full_attention × 8
                       全注意力层在索引 3,7,11,15,19,23,27,31（full_attention_interval=4）
hidden_size            2560
head_dim               256      num_attention_heads 16    num_key_value_heads 4
linear_num_key_heads   16       linear_num_value_heads 32
linear_key_head_dim    128      linear_value_head_dim   128
linear_conv_kernel_dim 4
max_position_embeddings 262144
vision: depth 24, patch 16, spatial_merge 2, temporal_patch 2, out_hidden 2560
```

## 3090 单卡滑窗实验

在已有的 `qwen35-tf-fla` 环境运行。脚本读取本机权重和视频，只在本机计算。默认每个窗口 3 个 block，处理 8 个 block。每组单独运行并输出 JSON 行。

```bash
conda activate qwen35-tf-fla
bash scripts/run_repro.sh --tiny
CUDA_VISIBLE_DEVICES=0 bash scripts/run_repro.sh | tee tokens.jsonl
CUDA_VISIBLE_DEVICES=0 bash scripts/run_repro.sh \
    --video /home/huangboran/jiasu/StreamingBench/Real_Time_Visual_Understanding/sample_1/video.mp4 \
    --question "What is happening in this video?" --blocks 8 --window 3 | tee video.jsonl
```

用实际存在的 MP4 替换示例路径。可用 `MODEL_DIR` 指定本地 checkpoint，用 `PYTHON_BIN` 指定解释器。无视频时使用合成 token。视频模式以每秒一帧、224×224 的图像块进行受控实验，固定绝对多模态位置并在最后追加同一个问题。五组复用相同视觉 embedding。显存峰值涵盖模型和保留的输入 embedding，计时从语言模型推理开始，包含记录摘要的开销，不含解码视频或视觉编码。

| 模式 | 窗口淘汰时的操作 |
|---|---|
| recompute | 从固定前缀和保留的块重新执行模型 |
| carry | 保留前缀 KV，移除过期块 KV，沿用递归状态 |
| scan | 在同样 KV 策略下从前缀状态和保留块的顺序仿射组合重建递归状态 |
| tree | 对保留区间按时间顺序应用线段树节点 |
| tree_fill | 同 tree，并用尾部存活 KV 填补过期槽，必要时平移三轴坐标、旋转全部缓存 key |

`block_kl` 是每个块末尾下一个 token 分布相对重算基线的 KL（方向为重算到实验组）；`question_first_token_kl` 在同一问题末尾测量。保留块的卷积状态和 attention KV 沿用历史上下文。GPU 采用 BF16 存储残差摘要 (D=A−I, B)，以 FP32 执行矩阵运算。4B 每个完整节点的摘要约 48 MiB。CPU 小模型保留 FP32 以检查代数正确性。输出包含问题前向至首 token logits 传回 CPU 的时间（question_forward_seconds），单次观测不代表在线 P95。

### 与论文实现的对应

第 3.2–3.3 节使用行状态 S；本仓库 GDN 状态布局为其转置，因此对前缀锚点执行 S + D @ S + B。扫描按块逐个作用；树只在插入时合并节点，淘汰时按顺序应用覆盖保留块的节点。第 3.4 节的尾部填充在重复淘汰中跟踪物理槽所属块，保持固定前缀。tree_fill 默认在新块或问题即将超过模型位置上限时平移，命令行可降低阈值来触发测试。

核心算法采用 PyTorch 和 Hugging Face DynamicCache，无 256-token 分页分配器或论文的融合 Triton 内核。缩短 KV 视图后，底层存储由 PyTorch 在后续重新分配时释放。视频采样和问题使用上述单样本设置。重算基线使用仓库 HF 模型，论文 Figure 7 使用 vLLM-Omni；该图的准确率面板使用 PhoStream backward questions。论文 Table 4 是 A100 40 GB 上的峰值显存消融。4B/3090 是迁移实验，以上计时和显存适用于本脚本。原文见 [Spool，arXiv v1](https://arxiv.org/pdf/2611.23228)。

```bash
python -m unittest repro.test_affine
bash scripts/run_repro.sh --tiny --blocks 8 --window 3 --rebase-limit 12
```

## StreamingBench 离线四选一评测

使用本地 `annotations/Real_Time_Visual_Understanding.csv`。按官方 CSV 的 `question_id` 解析视频目录，按 `time_stamp`（HH:MM:SS 或 MM:SS）截断解码。在提问前每秒采样一帧，各策略共享同一组图像特征、前缀、问题和四个选项。短于窗口的题也计入准确率。GPU 上使用 32-token 分块三角求解构造残差摘要，再依时间顺序合并；测试将 66-token 块与逐 token 原生 GDN 对照。

```bash
conda activate qwen35-tf-fla
python -m unittest repro.test_affine repro.test_benchmark
CUDA_VISIBLE_DEVICES=6 bash scripts/run_streamingbench.sh --window 3 --limit 5 --output qa-first5.jsonl
```

省略 `--limit` 会运行完整的实时视觉理解 CSV（公开版本 2,500 题）。`--offset` 可指定首行偏移；每次使用新的输出文件名。脚本默认沿用上文的本地数据集和模型路径，也支持 `DATASET_DIR`、`MODEL_DIR` 和 `--annotations`。长视频从头处理至提问时间，单卡首轮建议先跑 5 题。运行中每道题完成后写入一行 JSON，最后写入汇总。

评分使用关闭思考的回答前缀，在 A/B/C/D 四个候选 token 中选最高 logit。报告配对预测、准确率、问题处全词表 KL、各 GDN 层相对重算的状态误差（问题前向结束时的 Frobenius 范数比，零范数层不计），以及淘汰帧数。查询计时覆盖从已有视觉 embedding 到首 token logits 返回 CPU。重算组计入保留窗口和问题的前向；其余组计入缓存上的问题前向。第一题全模式预热一次后再计分。P50/P95 是所选离线题目的时间统计。视频读取、视觉编码、状态诊断和在线排队均在该计时范围之外。脚本使用 HF 全量重算参考与受限选项评分；论文在线部分另外包含按墙钟到达、忙时丢弃问题和 vLLM 基线。

标注来源：[StreamingBench 实时视觉理解 CSV](https://huggingface.co/datasets/mjuicem/StreamingBench/blob/main/StreamingBench/Real_Time_Visual_Understanding.csv)。

### 3090 层级诊断

```bash
CUDA_VISIBLE_DEVICES=6 bash scripts/run_diagnostics.sh --output diag-sample1.jsonl
```

脚本默认使用上述 4B 权重、sample_1 视频、8 个块和窗口 3；可用 `--video` 与 `--model` 覆盖路径。使用新文件名以保留之前的结果。CPU 验证用 `bash scripts/run_diagnostics.sh --tiny --output diag-tiny.jsonl`。

* `gdn` 行在同一非零前缀状态和同一组输入上比较实际选用的核、FP32 原生逐 token 递推、FP32 摘要和 BF16 摘要，记录核名、块长、层号、相对 Frobenius 误差和最大绝对误差。FP32 递推在 FP32 中归一化 key；生产摘要沿用输入精度归一化。多块累计项从前缀开始重放 BF16 摘要；最后追加单 token 检查 recurrent kernel。
* `tree_vs_scan` 行比较两种重建产生的全部块末尾及问题 logits。KV 检查分成只填充、填充并强制平移两轮。每次淘汰先用唯一 token ID 对照上一步同一模式的 KV，要求存活 token 的 K/V 搬移逐元素完全一致。然后在相同逻辑顺序及位置坐标中比较两种模式与 tree 的每层 K/V，记录首次非零差异。跨模式差异可含舍入与前层误差传播。
* `complete` 表示诊断执行完毕，含每项 GDN 最大相对误差及其层和块号（均从零开始）。误差大小需结合精度解读。脚本为对照而在 CPU 保存参考 KV；运行时间不作为性能测量。

### 固定 Q/K/V 的 attention 排列对照

```bash
CUDA_VISIBLE_DEVICES=6 bash scripts/run_diagnostics.sh --attention-order --output attention-sample1.jsonl
```

以 tree 的实际前向作为输入，在每次淘汰后追加新块时捕获每个全注意力层的旋转后 Q、完整 K/V 和实际掩码。保持前缀和当前块顺序，模拟从视频开始累计的尾填槽位顺序，验证置换前后可见性完全一致。记录实际 eager/SDPA 接口在原顺序重复执行的误差、仅置换 KV 的误差，以及 CPU FP32 显式 softmax 的相同对照。每层都把原始结果送回下一层。数值为门控和输出投影之前的 attention 输出；全程关闭坐标平移。默认 8 个块、窗口 3，在 4B 的 8 个全注意力层上产生 40 条对照。末行汇总首次非零差异和最大相对误差。使用新的输出文件名。

跨视频配对评测可从全部视频无放回抽样，每个视频随机取一道题；相同标注和种子可重现选择。每题在全部模式上执行并保留 question_id。

```bash
CUDA_VISIBLE_DEVICES=6 bash scripts/run_streamingbench.sh --window 3 --sample-videos 20 --seed 7 --output qa-20videos-s7.jsonl
```

### P0：窗口、分阶段耗时与显存

```bash
CUDA_VISIBLE_DEVICES=6 bash scripts/run_performance.sh --output p0-3090.jsonl
```

默认扫描 3、8、16、32 个 block，是本项目为 3090 选择的窗口容量。论文 §2 的 Figure 3 使用 Qwen3.5-9B、A100、128 **帧**的窗口比较重建与追加；§3.1 同时约束帧预算和 token 预算，允许每块帧数、token 数不同。此脚本按当前视频前端每秒采一帧，每帧一个图像块。

默认对所有窗口复用同一视频前 72 个块的 embedding 和同一个问题。每个模式、每种窗口先完整预热一遍，再轮换模式顺序重复三轮。只统计所有窗口共同的末尾 8 帧，此时已越过最大环形窗口的首轮回绕。可指定 `--windows 3 8`、`--frames 12`、`--repeats 5`。自动所需时长为 2×最大窗口+测量帧数秒；可通过 `VIDEO_PATH` 选长视频，输入不足会报错。

* `ingest` 是单独一趟测量、同步至设备完成的每块语言模型摄入墙钟毫秒数，含缓存维护。视觉预编码在扫描前进行。另一趟使用当前 CUDA stream 的 events，记录每帧的 KV 整理、状态重建、跨层摘要构造之和及摘要插入（树模式包含更新祖先）。分项不能直接相加代替整帧耗时。
* 问题前向从同步后的请求开始计至首 token logits 返回 CPU；重算模式在请求内处理整个保留窗口。其余模式在请求前摄入。若需要有意义的查询 P95，可调大 repeats；默认每窗口每模式只有 3 个查询样本。
* `summary_bytes`、`attention_kv_bytes` 是最后一帧后、提问前的常驻张量底层存储，去除重复引用。按需重算模式在此时两者均为零。峰值是独立整帧趟中 PyTorch CUDA allocator 的 max_memory_allocated，含模型和共享输入，未计入 allocator 之外的 CUDA 分配。
* JSONL 逐趟保存原始样本，每个窗口输出五组的 P50/P95 和样本数，最后打印 scan/tree 对照表及树更快的实测窗口列表。需要新文件名。CPU 流程检查可用 `bash scripts/run_performance.sh --tiny --windows 2 3 --frames 2 --repeats 2 --output p0-tiny.jsonl`。

### P1 配对质量实验与容量检查

```bash
CUDA_VISIBLE_DEVICES=6 bash scripts/run_streamingbench.sh --sample-videos 100 --seed 7 --window 3 --output qa-100-s7.jsonl
python -m repro.quality qa-20videos-s7.jsonl
CUDA_VISIBLE_DEVICES=6 bash scripts/run_performance.sh --fit-window 128 --output fit128.jsonl
```

100 视频实验每视频一题；省略抽样参数可评测整个 CSV。新输出保留四个选项 logits 和最高两项的分差。末行 paired 按 carry→tree、scan→tree、tree→tree_fill 给出得失题、改选题号和准确率差（百分点）；95% 百分位区间用种子 7 对视频有放回抽样 2,000 次，同一视频的所有题一同进入样本，统计量按题数加权。区间只刻画当前数据集的抽样不确定性。旧版已完成 JSONL 可在 CPU 直接分析；旧数据的选项分差显示为 null。

容量检查只运行一次 tree，默认本地视频需至少采出 129 帧（可用 VIDEO_PATH 指定），完成首轮淘汰及问题前向后报告 PyTorch 峰值分配。不重复预热、轮换模式或进行分项性能测量。容量结果不能用作稳态延迟。

种子 7 的 100 视频实验较长。可将同一选择列表分成 10 份，每份 10 题（以下命令从仓库根目录运行）。只需重跑未完成的小批次；单个分片使用新文件名，合并时提供每个分片的一份完整输出。合并工具检查模型、窗口、题目列表摘要、分片编号和题数，再按视频计算总体区间。

```bash
for i in {0..9}; do
  CUDA_VISIBLE_DEVICES=6 bash scripts/run_streamingbench.sh --window 3 --sample-videos 100 --seed 7 \
    --shards 10 --shard "$i" --output "qa100-s7-part$i.jsonl" || break
done
python -m repro.quality qa100-s7-part{0..9}.jsonl > qa100-s7-report.json
```

### 一键长视频窗口对比（3 → 64 → 128）

```bash
conda activate qwen35-tf-fla
bash scripts/run_window_sweep.sh
```

默认使用 GPU 6、当前服务器数据/权重目录，固定种子 7，从提问时间超过 128 秒的题中抽 10 个不同视频，每个视频一题。三个窗口使用完全相同的题号、提问时刻、1 FPS、224×224 视觉输入，实际帧数必须大于 128。每个窗口依次完成五种策略，每个窗口首个未完成样本先对各模式预热至首次淘汰；正式测量轮换模式顺序。此样本集专门测长上下文，和旧的未筛选样本集分开报告。可设置 CUDA_VISIBLE_DEVICES、N_VIDEOS、SEED、MODEL_DIR、DATASET_DIR、RESULT_DIR。更换配置时指定新的 RESULT_DIR。

结果默认位于 results/window-sweep，包含输入清单、日志、每题原始预测/分数、观测帧数、完成淘汰后的逐帧耗时、每窗口汇总，以及最终 comparison.csv。原命令重启可复用配置一致且已完成的题目；正在运行的那题从头计算。表中准确率按题统计，摄入 P50/P95 按发生淘汰的帧统计，查询 P50/P95 按问题统计。摄入与查询计时覆盖语言模型和缓存处理，视频解码与视觉编码单独记录。重算组在查询时重算保留窗口，逐帧摄入列留空。峰值显存取各题推理期间 PyTorch 活跃分配的最大值，包含模型和已编码的输入；摘要和 KV 列是提问前的常驻存储。该离线实验不含实时到达、排队和网络传输。

### StreamingBench 全量双帧 block 实验

本入口使用发布的五个主 CSV，共 900 个视频、4,500 题，并另报 `Proactive_Output_50.csv` 的 50 条标注。主集与 50 题版本分别计分。数据准备固定到 Hugging Face revision `48872fa707124474ce4c5172ddc58efb8bc88058`。若服务器只有此前实验的实时视觉子集，先补齐缺失文件。全套 ZIP 合计约 189 GiB，准备程序逐包解压，保留已有视频，优先使用数据根目录已有的同名 ZIP。

```bash
python -m repro.prepare_stream "${DATASET_DIR:-/home/huangboran/jiasu/StreamingBench}"
bash scripts/run_full_stream.sh --preflight
CUDA_VISIBLE_DEVICES=6 bash scripts/run_full_stream.sh
```

脚本沿用原模型和数据目录，支持 `MODEL_DIR`、`DATASET_DIR`、`RESULT_DIR`。默认依次评估 128、64、4 帧。两帧组成一个叶节点，小窗口取 4 帧以便整块淘汰。只测 128 帧时可传 `--windows 128`。同一命令可续跑，每个窗口在 `results/full-stream-pairs/w*/report.json` 汇总。普通题按视频、主动输出按指令保存检查点。

每秒采一帧，沿用 224×224 的视觉预处理。每个 block 拼接两帧的 embedding 和各自的原始位置，再做一次模型前向和摘要。题目落在 block 第一帧时，先按块淘汰，再从保留的状态分支读取该帧；流末端允许单帧尾块。窗口已满时，奇数秒提问可见 W−1 帧，偶数秒可见 W 帧。所有对照共享这一规则。视觉特征先离线生成并保存在主存，回放时按需送入 GPU，查询分支的 GDN、卷积和 KV 状态与视频主流隔离。

- `recompute` 在提问时重算可见窗口。`recompute_each_block` 在每个 block 到达时重算窗口，两者都保留为调度对照。
- `carry` 淘汰过期 KV，继续更新 GDN state。`scan` 从固定前缀逐块重建，`tree` 使用区间摘要重建。
- 四选一题使用首 token 的 A/B/C/D 候选分，保存逐题预测和相对 `recompute` 的全词表 KL。顺序问答使用官方协议的历史标注答案。Omni-Source 的 1,000 题均使用仅视觉输入。
- 主动输出从指令后第一秒起逐秒比较 yes/no，到首次 yes 或标注触发时刻后 4 秒停止。触发后用原始指令贪心解码最多 32 token。报告触发误差在 1、2、3、4 秒内的比例、漏触发数及输出文本匹配。触发时间按视频时间计，查询耗时按实际运行时间计。
- `query_ms` 包含分支复制或窗口重算，到得到首 token logits 为止。`eviction_block_ms` 是满窗后每次 block 接入的 P50/P95，单位为毫秒/块。首次淘汰及之后每 32 次淘汰采样一次维护阶段耗时。
- 普通题按全部标注时刻提问，并以同一视频终点单独回放一次，只问最后一题。`replay_seconds` 与 `one_last_query_replay_seconds` 可比较两种提问频率。`vision_and_replay_seconds` 把共享预处理耗时加回每个模式的实际回放耗时。这些时间衡量单流计算开销，未模拟排队、并发或实时帧到达的等待。
- 准确率按数据集和过期程度给出配对差异，95% 区间按视频重采样。主动输出与选择题分别报告。不同触发时刻会改变主动输出实际处理的帧数，比较流速时优先使用固定终点的选择题结果。

[数据卡与六份 CSV](https://huggingface.co/datasets/mjuicem/StreamingBench/tree/48872fa707124474ce4c5172ddc58efb8bc88058/StreamingBench) · [官方评测实现](https://github.com/THUNLP-MT/StreamingBench/tree/main/src/benchmark)

只运行四个核心对照可使用以下命令。题目、可见帧和打分协议均与完整实验一致；额外的逐块重算和单题回放仍可用默认命令单独评估。为不同配置使用各自的结果目录。

```bash
CUDA_VISIBLE_DEVICES=6 RESULT_DIR=results/full-stream-core bash scripts/run_full_stream.sh --core
```

### DeltaS 与 carry 的同预算对照

`scripts/run_deltas.sh qa` 默认回放 StreamingBench 实时视觉理解的 500 个视频 / 2,500 题，沿用 1 FPS、224×224、两帧一块与标注提问时间。三个方法都连续更新 GDN，保留原始 RoPE 坐标，按同一每层 token 预算在 block 前向完成后整理全注意力 KV。近期对照保留 sink 与最新 token；uniform、deltas 保护相同的近期区和 sink，在中间历史按原始到达时间分桶。uniform 使用固定种子的均匀随机优先级，deltas 使用逐层相对 Frobenius 范数变化的平均值，同块分值相等时用相同随机优先级打破平局。配额空缺按优先级补足，保留集合按原始顺序排列。奇数帧问题在单独分支只读取已到达的第一帧。实验参数对齐本项目，原论文使用 9B、2 FPS。

```bash
CUDA_VISIBLE_DEVICES=5 bash scripts/run_deltas.sh qa --budget 8192 --out results/deltas-8k
CUDA_VISIBLE_DEVICES=5 bash scripts/run_deltas.sh capacity --budget 8192 --output capacity-8k.jsonl
```

QA 每视频保存检查点；同一结果目录同时只运行一个进程。report.json 给出全部题、淘汰前后及 Counting 的准确率、视频聚类配对区间、时延和显存。QA 时间基于预编码输入，模式顺序按视频轮换。设置 `--videos 5 --out results/deltas-smoke` 可试跑前五个视频。旧的按帧预算的 carry 实验与这里按 token 预算的 recent 对照分别比较。

容量测试共享一份模型权重，为每路分配独立且已满的 GDN 和 KV 缓存。单 GPU 单线程轮转，使用相同预处理图像构造受控负载，每路每轮实际执行两次视觉编码、一块语言模型接入及淘汰；每路默认每四块触发一次短问题并算到首 token logits。按同步到达和实测服务耗时计算虚拟到达队列。默认测 12 轮、1 FPS、查询 P95 上限 2 秒；实时通过要求每路完成时间均在下个块到达前且查询 P95 达标。排除视频解码、网络、文本续写与动态批处理。逐策略倍增再二分搜索，JSONL 记录各探测点、OOM、显存与延迟。max_tested_fit 是通过完整测量的最大已测显存容量，max_tested_realtime 是满足该负载期限的最大已测路数；搜索假定容量随负载单调，时延有抖动，临界值可增加轮数复测。达到 `--max-streams` 时结果为下界。应在独占空闲卡上执行，严禁与正在计时的 QA 在同一卡同时跑。

### DeltaS 事件记忆与单卡并发

`event-qa` 在同一条 DeltaS 视频轨迹上对每道题做配对实验。视频流采用 1 FPS、224×224、两帧一个 block、默认每个全注意力层保留 8,192 个历史 token。事件划分和检索是本项目的扩展。原有 `qa` 与 `capacity` 仍可运行。

1. **归档。** DeltaS 依据 GDN 状态变化选择常驻 token。每次淘汰前，将所有全注意力层对应的 K 和 V 用原 dtype 复制到 CPU，按绝对 token 序号建立索引。一个 block 可以部分常驻。整个已处理视频的 KV 分布在显存和内存两处，每路都有独立的 GDN、KV 和事件索引。
2. **事件。** 取第一个全注意力层 RoPE 前的归一化 K，对 block 内 token 求均值，展开各 KV 头并做 L2 归一化。相邻 block 与当前事件向量和的余弦相似度达到阈值时合并。默认阈值 0.85，每个事件最多 4 个 block。事件只使用提问时已到达的帧。
3. **换入。** 先在常驻 KV 的独立分支上运行提问。用同层 RoPE 前的 Q 提取题干表示，沿题干 token 和共享一个 KV 头的 query heads 求均值。按与事件向量的余弦相似度排序，选择最多 3 个有缺失 KV、且能完整装入的事件。保护原有 sink 和近期区，命中事件中常驻的片段直接复用，剩余位置按原 DeltaS 优先级填充。只传输所选事件缺失的 KV，按绝对 token 序号排好再回答。历史 K 保留原始多模态 RoPE 相位。问答结束后丢弃分支，视频主流继续按 DeltaS 接入。CPU 保存的是这些 token 当时实际生成的 KV，历史 GDN 继续采用 carry。
4. **评估。** 输出原 DeltaS 和事件换入两组首 token 选项 logits。事件查询计时包含首次提问、检索、CPU→GPU 传输和发生换入时的第二次问答。奇数帧的共用分支接入计入两组。两组共享包含归档的视频接入开销，分别计量查询。整体吞吐包含解码、视觉编码、视频接入、两组作答和写检查点。首 token 计时使用已经编码的问题输入。检索分数是未经训练的启发式，准确率收益需要用配对结果验证。

在项目环境中选择一张空闲的 3090。可先缩小预算检查两路视频确实触发换入。

```bash
CUDA_VISIBLE_DEVICES=5 bash scripts/run_deltas.sh event-qa \
  --videos 4 --budget 1024 --recent 128 --topk 2 --batch 2 --out results/event-smoke
```

然后用目标设置测并发，再按实测速率运行实时视觉理解全量 QA（500 个视频，2,500 道标注题）。
容量脚本默认从 1 路试到最多 16 路。这里用每路至少 256 帧的预热历史和 12 轮测量。可用 `--history-blocks` 匹配实际归档时长、`--max-streams` 扩大搜索、`--archive-gib` 设置 **CPU 归档张量** 总预算，各命令使用相同的归档设置。

```bash
CUDA_VISIBLE_DEVICES=5 bash scripts/run_deltas.sh event-capacity \
  --budget 8192 --history-blocks 128 --rounds 12 --max-streams 16 --out results/event-capacity
CUDA_VISIBLE_DEVICES=5 bash scripts/run_deltas.sh event-qa \
  --budget 8192 --capacity-report results/event-capacity/capacity.json --out results/event-8k
```

- **并发实现。** 一份模型权重，视频接入的语言模型前向有实际 batch 维。每行独立计算 DeltaS 分数、选取不同 KV。相近时长的视频同批，结束的行移出，奇数帧提问使用该行的独立分支。当前视觉编码和不同问题的问答逐个执行。QA 遇到 CUDA OOM 或预计超出 CPU 归档预算会拆小批次，并复用已落盘的视频。单路仍超限会报错。单卡容量由显存、主存和延迟预算共同决定。
- **容量报告。** `capacity.json` 的 `max_tested_fit` 是该归档时长、主存上限下成功运行的最大已测路数，达到搜索上限时只能作为下界。`max_tested_realtime` 另要求同步到达的两帧块全部在下个块到达前完成，且同轮突发提问的到达至 logits 的 P95 达标（默认每 4 块同时提问一次、1 FPS、2 秒期限）。`recommended_offline_batch` 选择有效测点中总帧吞吐最高的批量，`throughput_vs_batch1` 给出相对单路的实测速率。该探针使用固定图像、真实视觉前向、短问题、已满 KV 和真实换入。探针耗时排除网络和视频解码，QA 耗时包含本地视频解码。临界点可延长测量复核。
- **内存和时间。** 当前 4B 配置每个历史 token 的全层 BF16 KV 约 32 KiB，8,192 个常驻 token 约 256 MiB/路。此外还需 GDN、模型、激活、KV 临时副本和 CUDA 工作区。超出热预算后，每多保留一小时采样视频，CPU 归档张量约增加 7.25 GiB/路（66 token/帧，1 FPS）。默认 `--archive-gib 8` 只约束归档张量，主机还需要空间存放预编码帧、事件索引和解码临时数据。长视频可以用较小批次，或在主存充足时增加预算。
- **结果。** 每个视频保留检查点和媒体排除记录，每道题有检索事件编号、原始 token 范围（左闭右开）、相似度、补回 token 数、传输字节和原始选项 logits。`report.json` 分别汇总全体、淘汰后、实际换入的题，报告准确率、独赢题数、按视频聚类的配对置信区间和查询时延。比较真实测试效率可用相同 `--videos` 在新目录分别跑 `--batch 1` 和容量推荐批量，对比 `last_measured_run.sampled_frames_per_s`。从空目录开始可保证计时覆盖同一组视频。

### 576×320 历史依赖、检索与证据利用实验

在 `qwen35-tf-fla` 环境中执行。默认用 GPU 6，读取本地 Qwen3.5-4B 和 StreamingBench 实时视觉理解全部 500 个视频。可以通过 `CUDA_VISIBLE_DEVICES`、`MODEL_DIR`、`DATASET_DIR` 覆盖默认值。

```bash
bash scripts/run_history.sh
```

每个视频独立保存，重复同一命令会跳过已完成且媒体未变化的视频。快速试运行可用 `bash scripts/run_history.sh --videos 2 --out results/history-smoke`。模型或实验参数改变时使用新目录。运行中用 `python scripts/history_report.py results/history-576` 查看已完成部分。结束后复制 `results/history-576/report.txt` 即可。视频 JSON 保留逐题预测、四选项 logits 和所选历史块编号，编号 j 对应从 1 开始的采样帧 2j+1、2j+2。

视频每秒采一帧，等比缩放并填边到 576×320。启动时用本机处理器核实新旧尺寸的视觉网格，旧尺寸只做网格检查。每帧独立编码，同一视频各组复用视觉特征。一个视频一次维护六条独立的 Recent 轨迹，另在提问时做重算和干预，累计耗时只用于估算实验进度。两帧一块，奇数秒问题单独分支，只接入该块首帧。沿用 sample_242 时间修正，短解码或损坏时只保留可验证前缀内的题。

- **H1** 固定前缀，按预算向下取整保留完整帧。默认预算 512、1024、2048、4096、8192、16384。Recent 只裁全注意力 KV，GDN 保留历史。Reset 从前缀重建，只读当前窗口帧，并重新编号位置。纯文本只给问题与选项。优先看有窗口外历史的同题 Reset 短长配对，以及 Prior 和 Concurrent 分组。比较反映当前模型在这段时间尺度上的收益，不能单独证明数据不需要历史。
- **H2** 默认从 2048 预算的 Recent 出发，在 16384 范围内完全被淘汰的两帧块中检索。沿用第一全注意力层 RoPE 前题干 Q 和历史 K 的余弦排序。一个候选固定两帧，以便对齐换入量。`event` 与 `random` 各换入相同数量的块（最多 3 个），移走相同的最旧常驻帧。`trim` 只移走这些帧。`restore` 临时恢复到长窗口，使用短窗轨迹当时产生的历史 KV，保持当前 GDN。`without_event` 和 `without_random` 分别从扩容分支去掉两组所选块，检查其对扩容收益的影响。这些消融只能提供间接证据。可选 `--evidence verified.csv` 接收人工核实的 `question_id,frame` 两列，每题一行，frame 从第 1 个采样帧开始。只对所属块完整进入候选集的题做命中统计和强制换入。
- **H3** 实时视觉理解 CSV 的提问时刻无法定位逐题证据。每个足够长的视频额外取一段独立副本，插入带颜色的几何图形和不同形状的干扰卡。位置与答案由固定种子及视频序号决定。比较单看目标、完整片段、短窗、随机、检索、强制命中。未命中时仅用目标替换排名末位。再固定其余 KV、位置和 GDN，只将目标两帧的 KV 换成同一前置状态下另一种颜色生成的 KV，统计答案跟随率与原色相对替代色的 logit 下降幅度。受控题独立计分，不能外推为原题的语义命中率。

报告的 Δ 为后者减前者的准确率百分点差，区间按视频聚类配对重采样。各分组区间未经多重检验校正。窗口上限限定了可检索范围，CPU KV 只保留该范围及页边界。缩小 `--short` 时需给 `--topk` 个两帧块与至少一帧近期信息留出空间。

### LVBench 长时记忆子集下载（103 个视频，846 题）

在 Linux 上用 Python 3.8+ 和 curl 即可准备数据，无需 GPU、模型权重或 Hugging Face 登录。

```bash
bash scripts/download_lvbench.sh
```

默认目录为 `$HOME/jiasu/LVBench`。也可通过 `LVBENCH_DIR` 或 `--dataset /path/to/LVBench` 指定。首次下载约 57.58 GiB，建议预留 **65 GiB** 可用空间。使用 [LVBench 官方标注](https://huggingface.co/datasets/zai-org/LVBench) 和 [lmms-eval 的视频分包](https://huggingface.co/datasets/lmms-eval/LVBench/tree/main/video_chunks)，请遵守原数据集的学术研究使用条件。可通过 `HF_ENDPOINT` 指定兼容固定版本下载的镜像。

从视频末尾提问，以标注时长向下取整到秒。参考区间长度为 1 至 60 秒，结束距提问严格超过 90 秒，其中 765 题超过 600 秒。这是项目自定义的流式回放子集，时间范围来自标注。脚本只准备数据，不执行推理。

- `annotations/lvbench-846.jsonl` 包含题目、四个选项、答案、视频文件名、提问时间及证据区间。用 `key` 与 `uid` 关联原始标注。
- `annotations/lvbench-846.csv` 是之前筛选的固定清单，下载时校验题号与文件摘要。
- `videos/<key>.mp4` 保存 103 个视频。全部视频分布在 14 个分包中，脚本逐包下载至 `.lvbench-cache/`，核对 SHA-256 和 ZIP 文件目录，按大小和 CRC32 校验解压内容，成功后清理该临时包。最终视频约 57.71 GiB。

中断后重复同一命令可续传。已通过校验的视频会跳过。如已有视频校验失败，脚本会停下并打印路径，将该文件移出后重跑即可。离线校验会读完整个视频目录，不逐帧解码。

```bash
bash scripts/download_lvbench.sh --annotations-only  # 只准备两份标注文件
bash scripts/download_lvbench.sh --check             # 离线校验标注和视频
```

### 视频下载期间的纯文本对照与换入分析

下面的实验都不下载或解码视频。输出写到 `results/memory-probe/`，原有评测目录只读。

```bash
conda activate qwen35-tf-fla
bash scripts/run_memory_probe.sh audit    # 仅 CPU，读取上轮三个窗口的逐题检查点
CUDA_VISIBLE_DEVICES=6 bash scripts/run_memory_probe.sh ovos     # 含 audit，再做 216 次纯文本问答
CUDA_VISIBLE_DEVICES=6 bash scripts/run_memory_probe.sh lvbench  # 仅需已下载的标注，3384 次纯文本问答
```

- `audit` 和 `ovos` 读取 `results/ovos-deltas`，可用 `--study` 更改路径。需要该次评测的 manifest 和三个窗口的完整逐题 JSON。分别统计不同选项数的准确率，以及 Event 新增或移出标注区间 KV 时，相对 DeltaS 的答对、答错变化。D/E 事后上限逐题挑两者中答对的一个，只衡量在原版 K=3 与不换之间选择的潜力。标注重叠和答对同时发生仍不足以证明因果。
- `ovos` 使用原评测的本地模型路径。`lvbench` 使用与正式评测相同的 `LVBENCH_DIR` 和 `MODEL_DIR` 默认值。两者都清空视觉输入和历史状态，保留原题及选项，逐题循环轮换选项。每个答案在每个位置出现一次，预测字母映射回原选项后计分。先对每题的各个顺序取均值，再对题目等权平均，避免四选一被重复加权。选项文字完全相同的题另列去重敏感性结果，原始全量分数照常保留。
- 查看 `audit.txt`、`ovos.txt` 或 `lvbench.txt`。两份纯文本实验还保存逐题 JSON。`ovos` 仅用原始顺序的文本答案与视频答案配对，95% 区间按视频聚类重采样。轮换结果反映对选项顺序的敏感性。Recent 在完整视频上接入，仍可通过 GDN 保留较早的信息。

### LVBench 上的 DeltaS、Event 和双向 KV 置换

下载完成后，用已有 Qwen3.5-4B 环境运行。需要 Linux、FFmpeg 和本地模型，默认 GPU 6、`$HOME/HERMES/models/Qwen3.5-4B`，可设置 `CUDA_VISIBLE_DEVICES`、`MODEL_DIR` 和 `LVBENCH_DIR`。

```bash
conda activate qwen35-tf-fla
CUDA_VISIBLE_DEVICES=6 bash scripts/run_lvbench.sh
```

默认按视频从短到长跑完 **103 个视频、846 题**。共采样 415,865 帧，每个视频只解码、编码和执行一次 DeltaS 接入。在完整秒末尾逐题独立作答，各题互不可见。开始时检查视频大小，每次处理前复核 CRC32。缺帧或解码失败不会按更短时间计分。单个视频的全部方法和题目通过检查后才写入检查点。重复原命令可续跑，未完成的视频从头开始。不要在同一输出目录混用不同窗口、种子、模型、推理代码或阈值。

```bash
bash scripts/run_lvbench.sh plan         # 下载中也能按已生成的标注检查文件数量
bash scripts/run_lvbench.sh --videos 1   # 可选试跑，之后运行全量命令即可复用
bash scripts/run_lvbench.sh report       # 另开终端，查看已落盘的视频
cat results/lvbench-w11/report.txt       # 全量结束后复制这份报告
```

每个视频的逐题预测、选项 logits、换入块、候选方案、耗时和证据重叠保存在 `results/lvbench-w11/videos/`。汇总时未跑完会标为“进行中”，生成 `partial.txt` 和 `partial.json`，全量生成 `report.txt` 和 `report.json`。按长度排序的中途结果可能偏向短视频。

W11 和 W90 都完成后，在仓库根目录运行逐题配对分析。脚本仅用 Python 标准库读取两组 `manifest.json` 和 `videos/*.json`，无需 GPU 或原视频，不修改检查点。

```bash
python scripts/compare_lvbench_windows.py results/lvbench-w11 results/lvbench-w90
```

使用默认目录时可省略两个路径。脚本按题号对齐 103 个视频的 846 题，按视频聚类重采样 4000 次，报告准确率和各方法相对增益的变化、两窗使用相同历史 6 帧的重算对照、检索命中与查询时延差。同视频其他题的 Top-3 对照仅统计与本题参考区间的时间重叠。

**实验条件** 576×320、1 FPS、182 token/帧、2 帧/块、4 个 DeltaS 时间桶，seed 7。默认 W11 对应 2048 token 上限，扣除前缀后按整帧取容量。保护前缀和最近 5 帧，其余位置可以来自任意历史时刻。W11 表示容量相当于 11 帧，只有 `reset_recent` 限定为连续的最后 11 帧。CPU 保留被淘汰的完整注意力 KV。按每 token 32 KiB 估算，最长视频的归档约 46.6 GiB，另需给视觉嵌入、索引和系统留内存。一次处理一个视频。

| 计分分支 | 干预方式 |
| --- | --- |
| `deltas` | 原有 DeltaS，不换入，沿用 GDN 状态 |
| `random` | 随机选 3 个可恢复的历史块，按原 DeltaS 优先级换出 |
| `event` | 原版 DeltaS + Event，固定换入检索前 3 块，按原优先级换出 |
| `forced` | 固定相同的前 3 块，优先换出与问题相关性低的常驻 KV |
| `matched` | 与 `bidir` 换入完全相同的块，仍按原优先级换出 |
| `bidir` | 同时比较换入与换出，选 0 至 3 块，允许拒绝 |
| `oracle` | 用标注时间优先选能补回参考区间的块，数量不足时用原排序补到 3 块 |
| `text` | 只给题目和选项 |
| `reset_recent` | 仅用最近 W 帧从头计算 |
| `reset_random`、`reset_oracle` | 从头计算，最近 W−6 帧相同，前 6 帧分别来自 3 个随机历史块或参考区间块。参考块不足时用随机块补齐 |

**双向决策** 沿用 OVO-S 实验中第一个全注意力层的 RoPE 前题干 Q 与块均值 K 余弦相似度。检索只在存在已卸载 KV 的完整两帧块中排名，未更改候选顺序。给 GPU 常驻 KV 也按所属块计算同一种分数。对原排名的前 1、2、3 块各自从同一份缓存规划一次，保留候选已常驻的部分。其余可替换的常驻行按问题相关性由低到高移出，同分沿用 DeltaS 优先级。只为实际缺失的 KV 行计费。

```text
净收益(k) = 换入行的分数总和 − 换出行的分数总和 − margin × 实际换入行数
净收益(0) = 0
```

取净收益最高的方案，同分优先少换。默认 `--margin 0.01` 是预设的每行余弦分差门槛，未按 LVBench 正确率调参。拒绝时复用首次答案，省去 KV 回传和第二次前向，仍需计算排序与决策。接受时只回传缺失的 KV，按原绝对位置合并到独立的问答缓存中。视频主缓存、GDN 和卷积状态保持不变。所有流式分支共用同一次接入与首次问答，只有标注对照使用参考时间选块。独立重算组清空 GDN、卷积及 KV，使用连续位置，避免旧状态泄露。

**如何读结果**

- `reset_random → reset_oracle` 和 `reset_recent → reset_oracle` 检验同等帧数下，提供指定历史片段能否提高答对率。`deltas → oracle` 检验固定流式状态时恢复相关 KV 的潜力。标注只给时间范围，抽样不保证包含答案。
- `deltas → event` 和 `random → event` 分别检验原版换入相对不换、随机换入的效果。`event → bidir` 检验整体新策略。`forced → bidir` 固定按问题换出的规则，检验允许少换或不换的作用。`matched → bidir` 固定实际换入量，检验换出对象的作用。
- W11 的 6 帧可交换空间可能被 3 个完整历史块占满，此时两种换出规则没有选择余地。报告列出实际换出对象不同的题数。可用 `bash scripts/run_lvbench.sh --window 44` 或 `--window 90` 单独检查更大容量，分别对应 8192 和 16384 token 上限。每个窗口需要独立接入全片。
- 准确率差用百分点，按视频配对重采样 2000 次计算 95% 区间。优先看全量结果，按时间间隔分组和多组比较属于探索性分析。覆盖与移出是参考区间内 KV 行占比的逐题均值，新命中表示补回至少一行参考 KV 的题占比。查询耗时含该分支所需的共享首次前向、排序、决策、传输和再答，独立重算组含重算，不含视频解码、视觉编码和流式接入。GPU 峰值为所有分支的整体 peak allocated，CPU 归档仅统计 KV 内容。

### LVBench 实验 A · 16K 常驻，回答时缩小 KV 窗口

目标是检验固定流式状态和历史块时，缩小问题可见的 Full Attention KV 能否提高准确率。默认读取已完成的 `results/lvbench-w90/manifest.json` 和全部 `videos/*.json`，按题冻结原 W90 Oracle 的 3 个块编号，包括原实验按分数补齐的块。旧答案只供复核。W90 检查点不含模型状态，需从原视频恢复一次 DeltaS 轨迹，八组共享该轨迹。在项目根目录运行全量实验。

```bash
conda activate qwen35-tf-fla
CUDA_VISIBLE_DEVICES=6 bash scripts/run_lvbench_answer.sh
```

| 操作 | 命令 |
|---|---|
| 只检查参考结果、标注和媒体文件大小 | `bash scripts/run_lvbench_answer.sh plan` |
| 可选，先跑最短的一个视频，重复全量命令时自动跳过已完成视频 | `bash scripts/run_lvbench_answer.sh --videos 1` |
| 另开终端查看已落盘的配对数据 | `bash scripts/run_lvbench_answer.sh report` |
| 查看完整可复制报告 | `cat results/lvbench-answer-a/report.txt` |

默认模型来自 W90 清单。支持 `MODEL_DIR`、`LVBENCH_DIR`、`--model`、`--dataset`、`--reference` 和 `--out`。结果与原实验分开保存，每个视频原子写入，配置不符时拒绝混用。中途汇总生成 `partial.txt` 和 `partial.json`，全部完成生成 `report.txt` 和 `report.json`。视频由短到长处理，阶段结果有长度偏差。

| 回答预算 | 问题前实际 KV 行数（含 3 个前缀 token） | 仅用驻留 KV | 固定 Oracle 块 |
|---|---:|---|---|
| 16K | 16,383 | A0 | A1 |
| 8K | 8,011 | A5 | A2 |
| 4K | 4,007 | A6 | A3 |
| 2K | 2,005 | A7 | A4 |

- 所有分支保护前缀和最后 5 帧。Oracle 组再固定 3 个完整双帧块，已驻留行去重，仅恢复缺失行。其余位置按同一份 DeltaS 优先级从高到低填满。两列各自从小到大严格嵌套。行数按每帧 182 token 取整，DeltaS 仍可保留部分帧。
- 回答使用独立的 GDN 和卷积状态副本。直接按原时间顺序收集已旋转的 K 和对应 V，沿用同一问题位置，不压缩 RoPE 坐标，不重算历史。每题轮换各组执行顺序。A0、A1 分别复核旧 W90 的 DeltaS、Oracle 预测，另核对 A1 的 KV 计数。若差异较多，请先核对模型、运行版本与接入轨迹。
- 主比较为 A1→A4。用 A0→A7 观察仅裁剪的影响，用 (A4−A7)−(A1−A0) 检查小窗口是否放大换入收益。固定的块未必覆盖所有参考行，因此另报实际新增且四档标注区间 KV 完全相同的子集。逐题等权，按整段视频配对重采样 4,000 次，给出 95% 区间。其他预算和分组为探索性分析，未做多重比较校正。
- 准备耗时含问题编码、选行、状态复制、必要回传与组装，查询耗时再加一次前向至取得选项分数。视频接入和预先确定的块检索不计入查询，不可直接当作在线检索时延。分支 KV 大小只统计问题前的全注意力张量，主流仍常驻 16K。GPU 峰值为各视频运行全程的最大已分配显存。
- 利用预先知道的块编号，CPU 对已卸载 KV 仅长期留存所选行。报告的预选归档大小不含视觉嵌入、临时页或索引，也不能外推到未知问题的在线归档。此实验测量给定历史块的回答效果，不评估自动检索。

### LVBench 实验 B · 自动找回历史，并按问题调整回答窗口

实验 A 中，固定标注块后，2K 比 16K 高 3.78 个百分点。只用驻留内容时，2K 比 16K 低 6.74 个百分点。实验 B 检验一个可部署的决策能否利用这种差异。它在问题到达时选择历史块和回答窗口，主比较是相同 W90 视频轨迹下的 **自适应策略与常驻 DeltaS**。复用 103 个视频、846 道题，重新接入每个视频一次，无需之前的结果目录。

在项目根目录运行。默认 6 号卡，模型路径为 `$HOME/HERMES/models/Qwen3.5-4B`，数据目录为 `$HOME/jiasu/LVBench`，可用 `MODEL_DIR`、`LVBENCH_DIR` 或 `--model`、`--dataset` 覆盖。

```bash
conda activate qwen35-tf-fla
CUDA_VISIBLE_DEVICES=6 bash scripts/run_lvbench_b.sh
```

| 操作 | 命令 |
|---|---|
| 检查数据清单、文件大小和归档估算 | `bash scripts/run_lvbench_b.sh plan` |
| 先跑最短视频，之后可直接执行全量命令 | `bash scripts/run_lvbench_b.sh --videos 1` |
| 另开终端汇总已完成的视频 | `bash scripts/run_lvbench_b.sh report` |
| 读取全量简报 | `cat results/lvbench-b/report.txt` |
| 用原权重在 CPU 回放排序，可替换为其他非负权重 | `bash scripts/run_lvbench_b.sh rerank --weights 0.5 0.25 0.25` |
| 可选的独立实验，CPU 归档与回传使用 INT8 | `CUDA_VISIBLE_DEVICES=6 bash scripts/run_lvbench_b.sh --archive int8` |

**资源和续跑**。默认保留原始精度，最长视频仅 CPU 归档 KV 就需要约 46.1 GiB，另有视觉嵌入、行号映射、临时张量和系统内存。实验 A 可预知所需块，实验 B 需要保留全部被驱逐的 KV。INT8 按行、层、K/V 和头分别存储量化值与 FP32 缩放系数，256 维头每组从 512 字节降到 260 字节，预计最长视频约 23.4 GiB 归档 KV。接入时仍按原精度传到 CPU，读取时在 GPU 解量化。INT8 可能影响答案，使用独立的 `results/lvbench-b-int8`，查看报告和重排时也带上 `--archive int8`。两种设置的 GPU 检索索引都随视频长度增长。

每个视频完成后保存 `videos/*.json` 及 `scores/*.npz`。同命令续跑会核对配置、代码和分数文件，跳过完整视频，中断的视频从头回放。参数变化时用新的 `--out`。中途报告为 `partial.txt/json`，全量为 `report.txt/json`。视频从短到长运行，部分报告有长度偏差。一次完整评测每题执行 23 个回答分支以配对比较，部署自适应策略只需其中一个。

#### 检索与决策

1. 主流保持 W90，采用 1 FPS、576×320、每帧 182 行、两帧一块。前缀和最后五帧始终保留。全注意力 KV 由 DeltaS 逐行淘汰，GDN 与卷积状态持续更新。冷块候选必须为完整双帧且至少缺一行。索引使用旋转前的 K，实际回答按绝对时序合并已旋转的 K 和对应 V。
2. 问题进入首层全注意力之前，提取题干 Q 与输入嵌入。语言分数由块均值 QK 和每帧四个区域的最大相似度按 35% 与 65% 融合。视觉分数比较已投影的图像嵌入与题干嵌入，属于待验证的相似度代理。标准化后对相邻双帧块按 0.2、0.6、0.2 平滑，语言与视觉按 60% 和 40% 粗排。
3. 对前 96 块用 INT8 索引计算题干逐 token 的最大相似度，分别在合并 GQA 组和逐注意力头两种粒度打分。候选内标准化后，粗排、逐 token、逐头权重分别为 0.5、0.25、0.25。检索只使用题干，模型回答时读完整题目和选项。
4. 以融合首选块上语言和视觉分数的较小值衡量一致性。对视觉时间轴循环移位最多 127 次，每次取所有候选中的最大一致性，计算达到原首选值的平滑比例。预设门槛 0.05、0.15、0.35 分别允许最多换 3、2、1 块，超过 0.35 或两路未同时为正则拒绝。该比例用于路由，尚未校准为正确概率。
5. 在 W90 上比较实际新增冷行和将被替代的热行的平均粗排分，收益不为正就减少一块重试。最终 K 为 0、1、2、3 时分别使用 90、44、22、11 帧等量的 KV 行。K=0 保留全部驻留 KV，K=1/2 时空余行由 DeltaS 优先级排名和问题相关度排名按 60% 与 40% 填充。私有回答缓存沿用主流的 GDN 与卷积状态副本，保留原 RoPE 坐标。首个 Q 投影会额外计算一次，每个解码层只前向一次。视频轨迹不受提问影响。

#### 实验与判读

- **B1 固定窗口**。驻留、随机、原 Mean-QK、融合、标注 Oracle 五组各测试 16K、8K、4K、2K。除驻留外每组固定同三个双帧块，跨窗口只改变其余驻留行。Oracle 使用标注时间，缺块按 Mean-QK 补足。仅 Oracle 和事后评价读取区间，自动决策不读区间或答案。
- **B2 检索**。报告 K=1、3、6、12、24 的新命中率和 K=3 平均新增覆盖。新命中要求实际补回至少一行原先缺失的标注区间 KV。逐级统计粗筛、精排和路由保留的题数，并与同视频其他问题的前三块对照。token 和 head 在相同的粗筛集合中比较，multi 额外读取驻留分支首、中、末全注意力层的 Q，仅用于检索诊断。离线重排限于原有候选，不能推断新答案。标注区间有重叠也不能保证找到了作答所需内容。
- **B3 自适应回答**。以 `resident90→adaptive` 的配对准确率差为主结果，逐题等权，按视频聚类重采样 4,000 次给出 95% 区间。另用相同换入块的 `wide` 固定 16K，用 `matched` 匹配自动窗口但沿用原 DeltaS 填充。比较两者可观察窗口影响，再比较 `matched→adaptive` 可观察填充规则影响。分组和其余比较均为探索性。离线试调过的权重应在独立视频上复验。
- **时延与空间**。自适应查询包含问题编码、检索排序、路由、缓存组装、必要回传和一次完整回答。固定分支不含预先选块的时间。主对照轮换执行先后，均不含共享的视频解码、接入与索引构建。报告列出查询时延 P50/P95、逐题增量中位数、回答前全注意力 KV、回传量、归档和索引大小。主流始终驻留 16K，GPU 峰值包含整次实验的各分支。

### LVBench 实验 C0、C1、C2 · 用 B 轮分数离线诊断

在项目根目录执行。只需 Python 3.10+ 和 NumPy，不加载模型、视频或历史 KV，不需要 GPU。默认读取已完成的 `results/lvbench-b`，将简报打印到控制台并另存到 `results/lvbench-c/report.txt`。

```bash
bash scripts/run_lvbench_c.sh
cat results/lvbench-c/report.txt
```

其他 B 目录可以作为第一个参数传入，例如 `bash scripts/run_lvbench_c.sh results/lvbench-b-int8 --out results/lvbench-c-int8`。脚本读取原目录的 `manifest.json`、`videos/*.json` 和 `scores/*.npz`，校验运行配置、关键代码版本、分数文件摘要、题号、原排名、命中与实际回传计数。仅有 B 汇总报告时无法运行。请保留 B 目录。重复运行会更新同一输出目录的 C 报告。

- **C0 门控归因**。以 Fusion 排名前三中第一个能补回缺失标注行的名次为准。用 B 的移位分数复算 K 上限，再与最终 K 比较。按第一次丢失证据的环节，互斥统计置信拒绝、置信截短、收益拒绝、收益截短和实际补回。若上限为 1 而首次命中在第 2 位，即使最终选 0 也归到置信截短。B 只保存最后一次收益值，无法还原每次尝试的具体收益。对漏掉的命中题，附带已实测的 Fusion 固定换入三块与驻留的准确率差，仅供事后分析。
- **C1 分数与门控**。测量 1−tail、融合峰值、前两名分差、前三标准化均值、首选块的语言与视觉分数、相邻块分数、token 与 head 前三重合度对 Fusion 新命中@3 的区分能力。以这八项拟合带 L2 正则的逻辑回归，给出折外 AUROC、分箱校准和 Brier 分数（JSON）。以训练折预测值的 90% 和 75% 分位数为阈值，验证折严格高于阈值才接收。接收时分别采用已测 `fusion90` 或 `fusion11` 答案，其他题用 `resident90`。仅回放这两种固定策略，不能推算新选块的答案或耗时。另在 B 原前 96 块中比较原融合、单路、token 与 head 等权、head 或粗排占 70% 的重排。
- **C2 多层融合**。直接使用 B 额外探测得到的多层聚合分数。比较全历史 multi、相邻平滑、multi 与 Mean-QK、区域、视觉或粗排各按 75% / 25% 标准化融合，以及 multi 与 Fusion 前 96 名等权倒数排名融合（常数 10）。`multi_short` 将多层分数限制在原粗筛候选内，`multi_fine` 在该集合内按 75% / 25% 融合多层与原精排。候选外没有逐 token 或逐头分数，不填造这些分数。B 未保存各层各头独立特征。新方法只能报告检索效果，验证问答与额外探测时延仍需运行模型。
- **统计口径**。按视频分五折，同视频问题始终同折。`c1_oof` 和 `c2_oof` 分别按训练折新命中@3 选方案，用该方案在留出折评估，同分优先原 Fusion 和原 multi。每题等权。命中要求至少补回一行原先缺失的标注 KV。覆盖为新增标注行占整段标注行的比例。按整段视频配对重采样 4,000 次，95% 区间固定折外预测，不包括重训波动。方案参考了 B 汇总，结果属探索性，后续应在独立视频上复核。

输出包括简报 `report.txt`、含各折选择和统计的 `report.json`、逐题表 `questions.csv`、原 Fusion 前三命中子集 `c0_hits.csv` 和候选排名 `rankings.jsonl`。CSV 中 `first_hit` 与 `*_first96` 的名次从 1 开始，0 表示范围内未命中，随机分支仅有 24 名。块编号从 0 开始，`cap` 为 K 上限，`k` 为实际块数，`last_gain` 在上限为零时未执行比较。分支名称列的 0/1 表示答错/答对。

### LVBench P0 · C3 / C4 / C5 保留 W90、只追加历史 KV

检验在保留完整常驻上下文时，多层检索能否提高回答准确率，以及从 Top24 重排到 Top3 有多少潜在收益。实验共享一次视频接入，每个问题独立作答。B/C 旧分数没有完整模型缓存，本轮从视频恢复轨迹，无需旧结果目录。

```bash
conda activate qwen35-tf-fla
CUDA_VISIBLE_DEVICES=6 bash scripts/run_lvbench_p0.sh
```

| 操作 | 命令 |
|---|---|
| 校验标注、媒体文件大小和主存估计 | `bash scripts/run_lvbench_p0.sh plan` |
| 先跑最短的一个视频 | `CUDA_VISIBLE_DEVICES=6 bash scripts/run_lvbench_p0.sh --videos 1` |
| 另开终端查看已完成视频 | `bash scripts/run_lvbench_p0.sh report` |
| 查看最终可复制简报 | `cat results/lvbench-p0/report.txt` |

默认数据、模型、6 号卡设置同实验 B。可用 `LVBENCH_DIR`、`MODEL_DIR` 或 `--dataset`、`--model`、`--out` 覆盖路径。原精度归档最长视频约 46.13 GiB 主存，另留视觉嵌入、映射、临时页及系统空间。可选 `--archive int8` 独立写入 `results/lvbench-p0-int8`，查看报告时也要带该参数。先用 native 与 B 轮保持一致。

视频处理按时长升序，部分报告存在长度偏差。每个视频写入 `videos/*.json` 和 `scores/*.npz`，用同一命令续跑或去掉 `--videos 1` 即可跳过完整视频。配置、代码、归档校验不一致时拒绝混用。中途汇总生成 `partial.txt/json`，完整结果生成 `report.txt/json`。分数文件按题序号保存各层每个完整块的余弦分数 `i_cos` 和缺失标注行数 `i_missing`，并含层号 `layers`、每块缺失行数 `cold`。

**缓存规则**。接入阶段沿用 DeltaS W90，1 FPS、576×320、每帧 182 行、每两帧一块、最近 5 帧受保护。问答阶段保留全部 16,383 行，按历史绝对行号取并集，已驻留行不重复回传。各层 K 保留原旋转坐标，问题位置不变。每次使用独立的 KV、卷积及 GDN 状态副本。下表给出所选块全部卸载时的上限，不含问题 token。GPU 峰值另含主流、权重、索引和临时张量。

| K | 选中采样帧 | 最多新增行 | 回答前最多 KV 行 | BF16 最多回传 MiB |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 16,383 | 0 |
| 3 | 6 | 1,092 | 17,475 | 34.13 |
| 6 | 12 | 2,184 | 18,567 | 68.25 |
| 12 | 24 | 4,368 | 20,751 | 136.50 |
| 24 | 48 | 8,736 | 25,119 | 273.00 |

- **C3 分层检索**。为每个完整双帧块保存每个全注意力层旋转前 K 的 FP32 均值。独立驻留探测取得题干 Q，按 GQA 分组求均值。各层余弦分数在全视频完整块上标准化后等权平均，候选要求至少一行已卸载。比较各单层、前半层、后半层、首中末的两两组合、全层及 B 轮首中末三层 Multi。报告 @1/3/6/12/24 新命中率及 @3 新增覆盖，新命中要求至少补回一行缺失标注 KV。层号从 0 开始。各层相对 Multi 的配对区间见 JSON。
- **C4 实际问答**。独立的 `resident` 不换入。`first3` 用首层选 3 块。Multi 固定沿用 B 轮首中末组合，未用 C3 成绩选层。K=3、6、12、24 为同一排序的嵌套前缀。`randomK` 随机加同样块数，`volumeK` 沿用同一随机顺序，按 Multi 实际新增行数截断，最后一块可能只取部分缺失行。两组对照分别检验块数与上下文长度的影响。主对照为 resident→multi3，逐题等权，按视频配对重采样 4,000 次，其他对照和事后分组为探索性。
- **C5 候选内标注重排**。`oracle24` 在 Multi 的前 24 块中取能补回最多标注行的 3 块，`oracle_all` 在完整可恢复历史中应用同一规则，同分沿用 Multi 排名。块互不重叠，能精确最大化标注新增覆盖。两组都实际前向，不按答案挑块。标注覆盖上限不能当作准确率上限。另报首次命中在第 4–24 位的子集。
- **计时**。每题 16 个计分分支，额外一次驻留探测供多层检索共享。组装与回答计入取并集、私有缓存、必要回传、问题编码和前向。Multi 总时延按题另加一次实测探测和三层打分排序，再取 P50/P95。驻留基线单独测量，其他对照仅报已知选块时的组装及回答耗时。均不含共享视频接入和 C3 额外消融。此处测多层检索的双前向代价，不代表单次前向方案的性能。

### LVBench P0 · C6 固定 Multi Top24，裁剪 W90 驻留 KV

原 P0 在 846 题上，W90 驻留答对 335 题（39.60%），完整追加 Multi Top24 答对 386 题（45.63%）。C6 检验删掉与题干匹配分数低的驻留内容能否继续提高准确率。主对照为同一次回放的 `full → query_swap`，逐题计算差值，按视频配对重采样 4,000 次。其余比较用于探索机制，未校正多重比较。

保留已跑完的 `results/lvbench-p0/{manifest.json,videos/,scores/}` 和原始视频。默认读取 native 结果，可用 `--reference` 指定原 P0 目录。原结果只有分数和块号，每个视频需重新接入一次。运行前自动校验全部参考文件。

```bash
conda activate qwen35-tf-fla
CUDA_VISIBLE_DEVICES=6 bash scripts/run_lvbench_p0.sh prune
cat results/lvbench-p0-prune/report.txt
```

- 只做预检用 `bash scripts/run_lvbench_p0.sh prune plan`。先跑一个视频可加 `--videos 1`，去掉后续跑。按视频保存检查点。
- 另开终端运行 `bash scripts/run_lvbench_p0.sh prune report`，中途写入 `partial.txt/json`，全部完成后写入 `report.txt/json`。简报列出相对旧 P0 的改选和 KV 计数差异。正式比较使用本轮重跑的基线。
- 13 个分支共享同一条 DeltaS 接入轨迹，问答使用独立缓存。保留原始时间位置、卷积和 GDN 状态。除纯驻留外，全部保护前缀、末 5 帧和原 Top24 的完整双帧块，包括已驻留的片段。只从其他驻留行中裁剪。记实际补回的缺失行数为 N。

| 分支 | 回答前全注意力 KV 行数 | 作用 |
|---|---:|---|
| `resident` | 16,383 | W90 驻留基线 |
| `full` | 16,383 + N | 完整追加 Top24，复核原 multi24 |
| `*_light` | 16,383 + N − ⌊N/2⌋ | 删除补回量的一半 |
| `*_swap` | 16,383 | 补回 N 行，移出 N 行 |
| `*_tight` | 11,651 | 压至 64 帧等量 |
| `minimum` | 最多 9,649 | 仅保留保护集合，重叠行去重 |

三档各测 `query`（优先保留题干分数高的块）、`random`（逐题固定种子打乱块顺序）和 `deltas`（保留原生高优先级行）。另测 `reverse_swap`，优先保留低分块。题干分数复用 P0 首、中、末全注意力层余弦值，各层在所有完整块上标准化再取均值。按块排序时，边界块按原驻留优先级截取，确保相同预算逐题行数完全一致。标注区间仅用于评估。

先看 `full → query_swap` 判断裁剪的净效果，再看 `random_swap → query_swap` 和 `deltas_swap → query_swap` 判断题干排序的贡献。分数只近似相关性。区间跨零时，不能据此认定提升或等效。各分支的补回量相同，裁剪可缩小回答 KV，但不会减少这次换入的数据传输。报告计时含独立缓存组装、回传、问题编码和一次前向，不含视频接入、探测、排序及选行规划。主流 W90 始终驻留。CPU 归档只留预先选定的块，不能据此估计在线全历史存储开销。

### LVBench P0 · 一次回放执行 C6、C7 和 C8

完整 P0 已跑完时，保留原始视频和 `results/lvbench-p0/` 下的 `manifest.json`、`videos/`、`scores/`。新入口读取原 native 检查点，单独写入 `results/lvbench-p0-expand/`。默认包含 C6，无需另跑 `prune`。

```bash
conda activate qwen35-tf-fla
CUDA_VISIBLE_DEVICES=6 bash scripts/run_lvbench_p0.sh expand
cat results/lvbench-p0-expand/report.txt
```

| 场景 | 命令 |
|---|---|
| 只校验原 P0、标注与视频大小，查看 RAM 估计 | `bash scripts/run_lvbench_p0.sh expand plan` |
| 先验证一条视频的全部 K，再去掉视频数限制续跑 | `CUDA_VISIBLE_DEVICES=6 bash scripts/run_lvbench_p0.sh expand --videos 1` |
| 单独的 C6 已经在跑或已完成，只执行 C7 和 C8 | `CUDA_VISIBLE_DEVICES=6 bash scripts/run_lvbench_p0.sh expand --skip-prune` |
| 另开终端汇总已完成视频 | `bash scripts/run_lvbench_p0.sh expand report` |

原 P0 的非默认路径用 `--reference` 指定。支持 `--dataset`、`--model` 和 `--out`。按视频原子保存，重复相同命令即可跳过已校验的检查点。改变 `--skip-prune`、模型、代码或参考结果需另设输出目录。中途汇总写入 `partial.txt/json`，最终写入 `report.txt/json`，报告时自定义路径需带 `--out`。先完成的多为短视频。各组汇总只使用所有分支均已完成的视频。

- **C6** 固定原 P0 的 Top24 和题干分数，复测上述 13 个分支。主比较为 `full → query_swap`。若本次排名与旧 Top24 顺序一致，复用 C7 的 Multi24 回答，否则单独组装原 Top24。驻留分支共享。
- **C7** 每题执行一次新的驻留探测，使用与原 P0 相同的 Multi 首、中、末层排序。取同一排名的前 24、36、48、64、96、128、192 块。每档完整保留 W90 并补回缺失行，固定原始 RoPE 和问题位置。每档对比同块数随机 `random` 及同补回行数随机 `volume`，后者在边界块截断。两种随机对照共享逐题固定的乱序列表，各档嵌套。使用当前回放的 Multi24 作基准，报告相对旧 P0 的排名集合变化和改选。主比较预设为 Multi24 → Multi96，另列相邻档、各档相对 24、随机对照的配对差和按视频重采样 4,000 次的 95% 区间。
- **C8** 单独用中间全注意力层（4B 的 L19）在 K=24、96 选块并实际作答，检验原 C3 中较高的新命中率能否带来准确率提升。选层参考过同一批数据，结果属探索性。
- **解读** 新命中要求补回至少一行标注时间段 KV。相邻 K 的新增命中指前一档零命中、当前档有命中的题数。报告列出样本最高准确率对应的全部 K、相邻档净增益、逐题时延差中位数和平均额外回传量。JSON 另含每增加 100 ms 和 100 MiB 的准确率变化，时延增量非正时不计算时延比值。区间未校正多重比较，跨零不证明饱和。一次试验中观察到的最高点不能确定总体最优 K。
- **资源与计时** 使用完整 native CPU 归档，按上轮最长视频约需 46.13 GiB，另留解码、视觉嵌入、映射和系统内存。Top192 最多新增 69,888 行，回答前最多 86,271 行。4B 每题最多回传 2,184 MiB，分批暂存每批最多 4,096 行（128 MiB）。回答 KV 最多约 2.63 GiB，GPU 还需容纳模型、主流、索引和临时张量。各分支依次运行，独立复制 GDN 和卷积状态。分支峰值为该次组装与回答期间 PyTorch 分配峰值，整轮峰值也含接入和探测。
- **时延口径** H2D 计同步 KV 数据复制，组装含选行、缓存构建、回传和问题编码。全注意力时间由 CUDA 事件累计，含投影和缓存更新，已计入问题前向。Multi 总时延逐题累加探测、排序和组装回答，驻留无需探测，均不含视频接入。C6 不计离线选行规划，随机对照及 C8 不计检索。原版 P0 与新入口的回传和计时方式有差异，宜在本轮内比较。

### LVBench P1-1 · 多事件空间筛选与等量回传

本轮只改变历史恢复的内容。完整保留 DeltaS W90 的 16,383 行，对同一视频接入一次，每题用一次新的驻留探测得到 Multi 排名。P0 结果目录可留作参考，运行不依赖它。使用相同视频、题目、原始时序和 GDN 轨迹，为每个回答建立独立缓存。此轮测量读时压缩，完整 native 历史 KV 仍在 CPU。

```bash
conda activate qwen35-tf-fla
CUDA_VISIBLE_DEVICES=6 bash scripts/run_lvbench_p1.sh
cat results/lvbench-p1-spatial/report.txt
```

| 操作 | 命令 |
|---|---|
| 检查标注、视频大小和主存估算 | `bash scripts/run_lvbench_p1.sh plan` |
| 先跑最短视频的所有分支 | `CUDA_VISIBLE_DEVICES=6 bash scripts/run_lvbench_p1.sh --videos 1` |
| 另开终端汇总已完成视频 | `python scripts/lvbench_p1.py report` |

默认数据 `~/jiasu/LVBench`、模型 `~/HERMES/models/Qwen3.5-4B`，可用 `--dataset`、`--model`、`--out` 覆盖。汇总时也需带自定义 `--out`。视频按长度升序，逐视频校验原文件 CRC 后运行。重复命令或去掉 `--videos 1` 自动跳过校验通过的完整视频。中途报告为 `partial.txt/json`，最终报告为 `report.txt/json`。最长视频归档约 46.13 GiB，另留视觉嵌入、主存映射和系统开销。GPU 新增 L19 原维区域索引预计最长约 492 MiB，整体峰值以实测为准。

**37 个分支**

| 组别 | 分支数 | 选择规则 |
|---|---:|---|
| `resident`、`multi24/96/192` | 4 | 驻留及前 K 个完整块的并集 |
| `query96_44` 等 | 24 | Top96 / Top192 × 每帧 20 / 44 / 92 行 × 四种策略 |
| `equal_dense` | 1 | 沿 Multi 排名依次补齐最靠前的帧，边界处截断 |
| `equal_query96` 等 | 8 | Top96 / Top192 × 四种策略，逐题匹配相同回传行数 |

**空间选择**。每帧的 10×18 图像位置分成 30 个 2×3 小区。L19 旋转前的 K 在小区内取均值，只用来选区，回答使用未合并的各层原始 KV。常规档包含两行视觉边界与 3、7、15 个小区。保留所有驻留片段，只传输缺失行，因此实际补回可少于名义预算。Top96 的 20 / 44 / 92 档最多回传 120 / 264 / 552 MiB，Top192 为其两倍。

- `random` 按题种子独立打乱每帧的小区顺序。各档使用同一排列的前缀。
- `uniform` 按步长 11 循环覆盖网格，按帧号改变起点。
- `query` 对 L19 题干 Q 按 GQA 分组，计算与各小区的余弦相似度。每帧每个题干 token 在 30 个小区上标准化并做 sigmoid，取各小区响应最强的两个题干 token 的均值。
- `diverse` 贪心选择，使用 0.5 相关性、0.3 尚未覆盖的题干响应增量及 0.2 距离已选小区的最小归一化曼哈顿距离。权重为预设探索参数，覆盖在帧内计算。

**主比较**为 `equal_dense → equal_query96`。所有 equal 分支逐题实际补回 7,680 行，在当前 4B BF16 下均为 240 MiB，回答前 KV 约 752 MiB。dense 优先集中恢复，所用块数随热行重叠变化。其他分支尽量平分各帧的冷行名额，不足时重新分配，优先补回缺失的边界符，最后一个区域可截断。相同 K 的四个策略在每个块上补回行数完全一致。常规 44 行档与这个严格等量对照单独报告。

**读报告**。图像新命中仅计首次补回至少一行标注区间内的图像 KV，排除只补到边界符的情况。覆盖比例含边界符，与 P0 口径相同。实补块数为平均每题至少补回一行的块数。每题查询时间计入该分支所需的探测、排序、区域选择、行规划、缓存组装、回传及一次正式前向，不含共享视频接入。驻留无需探测。区间按视频配对重采样 4,000 次，其他比较属探索性。注意本轮尚未验证固定 16K 回答窗口、量化归档或异步传输。

`videos/*.json` 保存 W90 热行、逐题 Top192、区域排列、逐块补回数、选项 logits 与分阶段计时。用 `lvbench_spatial.decode_order(record["orders"]["query96"], 96)` 可取出按检索排名、块内帧序排列的 192×30 小区编号，供后续固定选区复验。

### LVBench P1-2 · 固定历史证据，比较驻留 KV 换出策略

从 `results/lvbench-p1-spatial/manifest.json` 和 `videos/*.json` 读取 P1-1 逐题 Top96 和区域排列。使用同一模型路径、数据集、种子，保留原目录。默认全量 103 视频、846 题，卡 6。每个视频解码与视觉编码一次，分别接入三条轨迹，**预计比 P1-1 耗时更长**。每条轨迹完成后独立保存，重跑同一命令自动校验并续跑。

```bash
conda activate qwen35-tf-fla
CUDA_VISIBLE_DEVICES=6 bash scripts/run_lvbench_p12.sh
cat results/lvbench-p12/report.txt
```

| 操作 | 命令或附加参数 |
|---|---|
| 仅校验数据大小、P1-1 记录与冻结区域 | `bash scripts/run_lvbench_p12.sh plan` |
| 最短视频跑通全部 23 分支 | `bash scripts/run_lvbench_p12.sh --videos 1` |
| 只跑 W90 主矩阵 / 补独立小窗 | `--phase matrix` / `--phase small`，可共用输出目录，依次执行 |
| 指定旧结果 / 新目录 | `--reference results/lvbench-p1-spatial --out results/lvbench-p12` |
| 运行中另开终端汇总已落盘数据 | `bash scripts/run_lvbench_p12.sh report`，如更改输出路径也要传 `--out` |

部分结果写入 `partial.txt/json`，三条轨迹全部完成才生成 `report.txt/json`。逐视频 JSON 在 `matrix/`、`recent/` 和 `deltas/`。跨轨迹统计只配对双方都已完成的题目。分开执行时会重新解码视频。可单独用 `--phase recent` 或 `--phase deltas` 补跑。

**主矩阵**。共享一条新的 DeltaS W90 轨迹 H。目标 C 取原 Query96 每帧前 7 区或 3 区，含两侧边界符，共 44 或 20 行。保留原绝对位置、各层 KV 和主流 GDN，每次回答使用独立缓存。保护前缀、最后 5 帧及 C 中已驻留的片段，只传输 C 中缺失的行。B2–B9 移出行数与实际传入行数相同，回答前恰好 16,383 行，问题 token 另计。每题校验冷行集合，记录 P1-1 到本轮的驻留集和预测变化。标注仅用于评估。

| 分支 | 保留规则 |
|---|---|
| B0 / B1 | 原驻留 / 全追加。B0 共用一份，B1 允许超过回答预算 |
| B2 / B3 | 热集内最新行 / 按题固定种子随机保留热集区域 |
| B4 / B5 | 四个时间桶内按原 DeltaS 优先级 / 沿用 C6 整块 Multi 相关性，块内按原优先级 |
| B6 | L19 旋转前 K 仅聚合热集中仍可见的 2×3 区域片段，题干各词与区域计算相似度，跨区域标准化后取最强两个词的平均响应 |
| B7 / B8 | L19 实际旋转后 QK 的区域注意力权重 / 删除区域引起的局部输出变化，均按区域现存行数折算 |
| B9 | B8 评分加四桶时间配额，空余额度按分数回填 |

B7–B9 共用一次分块的 FP32 因果注意力计算，包含问题自身可见位置。区域权重和为 m，加权 V 之和为 u，完整输出为 o。B8 在每个头、每个题干词及最终读出位置计算 `||u − m·o||₂ / max(1 − m, 1e−6)`，再平均并按行折算。该量描述单层门控和输出投影之前、单独删除一个区域的变化。多区域同时删除后的最终答案需实测。视觉边界符各自独立，区域同分时按行序，配额边界允许截断。主比较为 44 行档 B2、B4 分别对 B8，B7 对 B8 用于判断 V 的额外价值。按视频配对重采样 4,000 次，区间未校正多重比较。

**独立小窗**。只测主档 44 行，Recent 和 DeltaS 分别从头接入，独立形成 GDN 及 KV。容量固定为 16,383 − 96 × 2 × 44 = 7,935 行，含前缀。各自评测驻留和追加同一 C 两个分支，目标与小窗重合时不重复填充。实际长度可能略低于 W90。这里比较的是不同接入轨迹，固定 W90 的选区只用于离线对照。B2 则只能从 W90 现存行中选最近行。

**时延与内存**。报告的读出耗时按题合计驻留评分、行规划、组装回传及一次回答。B7–B9 均计联合评分成本。共享探测单列，冻结的历史检索与区域选择未重新计时，不能直接与 P1-1 在线总时延比较。接入与阶段耗时均不包含解码和视觉编码。CPU 仅留存该视频所有题目所需的目标冷 KV，公布的预选归档大小不能外推为在线内存占用。

### LVBench P1-3A · Recent 和 DeltaS 的召回收益为何反转

第一步只读 P1-2 已完成的两个小窗检查点，用 CPU 计算逐题配对的增益差、纠错和改错，并单独看两者原先都错、都对、仅一方答对的题。使用默认路径时运行以下命令。

```bash
bash scripts/run_lvbench_p13a.sh audit
```

结果在 `results/lvbench-p13a-e0/audit.txt` 和 `audit.json`。可用 `--previous` 指定 P1-2 目录。这里的同一历史目标指相同的绝对行号集合。两个接入轨迹生成的 K、V、GDN 以及与历史目标重叠的行数都可能不同。

第二步在 GPU 上独立接入两个小窗口并做干预。默认使用 P1-1 的 `results/lvbench-p1-spatial` 冻结目标，独立检索分支只使用各自的缓存和索引。每个视频解码及编码一次，顺序接入两次，按视频保存并续跑。

```bash
conda activate qwen35-tf-fla
bash scripts/run_lvbench_p13a.sh plan
CUDA_VISIBLE_DEVICES=6 bash scripts/run_lvbench_p13a.sh
cat results/lvbench-p13a-e0/report.txt
```

- 新版写入 `results/lvbench-p13a-e0`，可用原命令断点续跑。旧版 16 分支检查点缺少新增分支所需的 KV 张量，无法直接补算。旧报告仍可用 `bash scripts/run_lvbench_p13a.sh report --out results/lvbench-p13a` 查看。
- 可先加 `--videos 1`，去掉后继续全量。运行时可用 `bash scripts/run_lvbench_p13a.sh report` 查看已完成视频的结果。未完成时写入 `partial.txt/json`。
- 每条流常驻 7,935 行，主档为 Top96 双帧块、每帧 44 行。默认 34 个分支。单条最长视频的原始历史 KV 约 46.4 GiB，另需留出视觉嵌入、索引、映射和交叉对照的内存。首条流独立检索完仅留干预所需 KV，再启动第二条流。
- 主存不足时用 `--frozen-only --out results/lvbench-p13a-e0-frozen` 运行 30 个冻结对照。此模式不测试独立检索。切换模式需分开目录。自定义旧目录用 `--reference`，模型及视频路径沿用 P1-2 的参数。

| 读数 | 实验问题 |
|---|---|
| E0-DD、E0-DR、E0-RD、E0-RR | 仅含前缀、冻结的 Query96 目标及终态。两字母依次指定 KV 来源和 GDN（含卷积）来源。D 为 DeltaS，R 为 Recent |
| G0-D、G0-R | 仅有三个前缀位置的 KV，读取对应轨迹的最终 GDN 和卷积状态，无视觉 KV |
| Eself-D、Eself-R | 独立检索后只读该流选中的目标，与 Dself、Rself 分别共用一次检索。仅默认模式包含 |
| T1、T5、T10、T20、T40，后缀 -D 或 -R | 以相同来源的 E0 为 0 帧起点，加回真实最近 N 个完整帧，观察连续上下文的边际作用 |
| D0、R0 与 Dfull、Rfull | 相同 W90 历史目标下能否复现原差距？D 表示 DeltaS，R 表示 Recent |
| Dself → Rself | 各自用自身轨迹的 Multi 排名和 L19 空间选区，Recent 的优势能否延续？时延计入探测、选区、组装、回传及回答，不含视频接入 |
| DDD → DDR、RRD → RRR | 完全固定产生 KV 的轨迹和回答前的 GDN，只改变保留哪些行 |
| Dcommon → DDD、Dcommon → DDR 等 | 在共同驻留行和冻结目标上，分别加入等量的 D 或 R 独有行。共同对照更短，单独比较时包含长度效应 |
| 等长三因素分解 | 依次切换 KV 来源、GDN 与卷积状态来源、保留行集合。对全部六种切换顺序的边际变化取均值，三项加和等于 RRR 减 DDD |

三字母分支共八个组合。第一个字母控制所有 K/V 的生成轨迹，包括召回的 K/V，第二个字母控制回答前 GDN 及卷积缓存，第三个字母控制驻留位置。共同部分保留两侧热集交集和全部冻结目标，差异部分按较少一方的行数，用按题固定种子从较多一侧抽样，维持相同长度并按原时间顺序组装。原始 full 分支未裁剪，可检查抽样的影响。混合轨迹仅用于诊断，分解会分摊交互作用，不能直接证明时序连续性或语义干扰。全部比较按视频配对重采样 4,000 次，未校正多重比较。


**怎样判断额外驻留行的作用**。主比较为 `E0-DD → Dfull` 和 `E0-RR → Rfull`。每对保持同一接入轨迹、GDN、卷积、问题位置和召回行，仅在右侧加回目标之外的驻留 KV。负值表示该组额外内容令准确率下降。报告同时计算两路收益之差，用 `Eself-D → Dself` 和 `Eself-R → Rself` 检查独立检索下的结果。各对照的回答长度可能不同，需结合等长三因素分解判断。

**行号与计时**。0 帧指不额外保留任何近期行，含通常保护的最后五帧。已驻留的召回目标仍参与回答，故 E0 和 Eself 均恰好是 3 + 96 × 2 × 44 = 8,451 行。T 组对相同目标和最近 N 帧取并集，DeltaS 已卸载的近期行也从归档补齐。所有分支按原位置排序并独立作答，G0 保留视频接入后的状态和原问题位置，不能当作纯文本基线。结果逐题保存目标行号的压缩差分、分支行号校验值和计时。新增表的时延为缓存组装至回答，不含共享探测与检索。KV 容量只统计回答前全注意力张量，不含主流、状态或暂存。

### LVBench 单轮验证 · 召回区域与驻留区域联合排序

```bash
conda activate qwen35-tf-fla
CUDA_VISIBLE_DEVICES=6 bash scripts/run_lvbench_joint.sh
```

默认评测已有的 LVBench 长间隔切分，103 视频共 846 题。只需原视频、切分文件和本地模型。使用 `LVBENCH_DIR`、`MODEL_DIR` 可覆盖默认位置。每个视频只解码、编码和接入一次，每题只探测和检索一次。最长视频的 CPU 冷 KV 约 46.4 GiB，另需索引、帧和程序内存。旧报告不包含实际 KV 和状态，不能离线重排出新答案。

- `bash scripts/run_lvbench_joint.sh plan` 检查文件大小并估计归档量。运行时另校验视频 CRC。
- `bash scripts/run_lvbench_joint.sh report` 随时汇总已完成视频。默认写入 `results/lvbench-joint/report.txt` 和 `report.json`。中断后重跑原命令，按视频续跑。可用 `--videos 1` 先跑最短视频。
- 仅测一个预设。沿用 P1-3A 的 DeltaS 自检索轨迹，驻留 7,935 行，接入时保护最近 5 帧。Multi 按题干检索 96 个双帧块，L19 选每帧 7 个 2×3 区域和两个边界符，共 44 行。标注区间不参与选择。
- `Eself-D` 只读召回目标，含前缀共 8,451 行。主实验 `joint` 保持同一预算，每个召回帧固定前 3 个区域和边界符（20 行），其余 4,608 行由召回目标与当前驻留区域共同竞争。`Dself` 读取目标和全部驻留行的并集，作为额外对照。
- 对候选并集按绝对行号去重。区域分数用旋转前的 L19 区域键与各题干词元查询的余弦相似度，按词元跨候选标准化并经 sigmoid 后取最高两个的平均。驻留碎片只汇聚实际存活的行。最终分数取 70% 区域分加 30% 经 sigmoid 的 Multi 块分。奇数尾帧参照完整块分布评分，只参与驻留竞争。权重与保底行数均为验证假设。按分数降序装入，附带可用边界符，必要时截断最后一个区域。
- 先选行再回传，按原始位置排序。三个回答分支分别复制状态，结束后检查主流 KV、GDN、卷积和驱逐元数据是否变化。查询时延逐题计入探测检索、各自规划和组装回答，排除共享视频接入与诊断。GPU 峰值含状态校验副本。

主判断取 `Eself-D → joint` 的准确率差，逐题等权，按视频配对重采样 4,000 次。全量 95% 区间下界大于 0 时再考虑展开消融。该切分已用于多轮探索，仍需独立样本验证泛化。

### OVO-S-Bench L2 的 DeltaS 换入实验

本轮检验同一道题上，扩大 GPU KV 容量是否会增加历史换入的准确率收益。使用 [ModelScope 发布版](https://modelscope.cn/datasets/JoeLeelyf/OVO-S-Bench) L2 中证据结束距提问严格超过 90 秒的全部 77 题。36 个视频约 19.85 GiB，原有 57 个视频中的对应文件可直接复用。只做本轮实验时无需另下其余视频。

```bash
conda activate qwen35-tf-fla
python -m pip install pyarrow
CUDA_VISIBLE_DEVICES=6 bash scripts/run_ovos.sh study
```

默认按需下载、校验并运行。使用本地 Qwen3.5-4B、GPU 6，路径可通过 `OVOS_DIR` 和 `MODEL_DIR` 覆盖。视频每秒取一帧，画幅 576×320，每帧 182 token，两个连续帧一个块。默认结果目录为 `results/ovos-deltas`。

```bash
# 仅查看题量、视频空间和采样量
bash scripts/run_ovos.sh study plan
# 可选试跑，单独保存结果
CUDA_VISIBLE_DEVICES=6 bash scripts/run_ovos.sh study --videos 1 --out results/ovos-deltas-smoke
# 已经下载过数据时，可离线校验并运行
CUDA_VISIBLE_DEVICES=6 bash scripts/run_ovos.sh study run
# 运行中查看已落盘结果
bash scripts/run_ovos.sh study report
# 完成后可直接复制
cat results/ovos-deltas/report.txt
```

也可分步执行 `study download` 和 `study check`。一个视频只解码、编码一次，依次计算 W90、W11、W44，每个视频的每个窗口独立保存。重复同一命令会跳过已完成的窗口。中途汇报会显示各窗口已完成题数。模型、代码、题集或种子变化时请用新目录。原有 `bash scripts/run_ovos.sh run` 保留上轮的 154 题协议。

#### 实验设计

| 实验 | 处理 | 主要比较 |
|---|---|---|
| A 同题窗口 | 2,048 / 8,192 / 16,384 token 对应 11 / 44 / 90 帧的容量，固定 K=3 | 七组准确率、证据覆盖、换入量与查询 P50/P95 |
| B 换入量 | 90 帧容量下 K=0、1、3、6、12 | K=0 复用 DeltaS，其他 K 取同一次题干排序的前 K 块 |
| C 记忆距离 | 90 帧容量下按证据结束距提问分为 (90,300]、(300,600]、超过 600 秒 | 分别 34、19、24 题，组内比较 DeltaS 和 DeltaS + Event |

窗口表示**常驻 KV 容量**。Recent 保留连续最近帧，DeltaS 可跨越更早的时段。同一窗口内两条轨迹均预留用户前缀，剩余预算向下取整为完整帧容量。三档实际视频 KV 分别为 2,002、8,008、16,380 token。提问使用独立副本，主流只接收已到达的视频。奇数秒问题单独接入最后一帧，避免读取后一帧。每题只在实际有效选项中比较首 token logits。

| 方法 | 实验含义 |
|---|---|
| Recent | 保留最近的连续 KV，GDN 持续更新 |
| DeltaS | 沿用项目中各层 GDN 相对状态变化量的平均分及四个时间桶，保护最近 5 帧，逐 token 选择其余常驻 KV |
| Recent + Event | 题干 Q 与整块历史 K 的 RoPE 前余弦相似度排序，换回完全驱逐的块 |
| DeltaS + Random | 在 DeltaS 的可补回块中按题目固定种子等概率无放回抽样 |
| DeltaS + Event | 用同一检索算法对 DeltaS 已部分或完全驱逐的块排序 |
| DeltaS + Oracle | 从可以补回标注证据的块中均匀选取，不足 K 个按检索排名补齐 |
| Oracle Reset | 从标注区间均匀选取最多 3 个两帧块，按容量补上最新完整帧，从前缀重算所有状态 |

窗口消融期间固定保护最近 5 帧，这给最小的 11 帧窗口留出 6 帧换入空间。检索遍及提问前已有的全部完整两帧块，换入时保护前缀、最近 5 帧和选中的块。Recent 按时间、DeltaS 按优先级填充其余位置。旧 K 保留原始 RoPE 相位，所有 KV 按绝对序号恢复，GDN 沿用各自主流的状态。部分常驻块只从 CPU 补回缺失行，因此各方法的 K 相同，实际传输量可能不同。Oracle Reset 使用完整帧，其输入和状态都可能与 DeltaS + Oracle 不同。只有标注对照用证据时间选取画面。

#### 报告解读

- **主指标**为 W90 中 `DeltaS + Event` 相对 `DeltaS` 的配对准确率差。报告末尾计算这个差值在 90 帧与 11、44 帧之间的变化。正值表示大窗口下换入的净收益更高。逐题配对，以视频为单位联合重采样 2,000 次得到 95% 区间。区间跨零时结论仍有不确定性，分组和多档 K 比较仅用于探索。
- **证据覆盖**按每题常驻的标注区间 token 数除以区间总 token 数再取平均。`新命中` 统计至少补回一个标注 token 的题占比，`证据移出` 统计换入时移走的标注 token 占区间总量的平均比例。两者可能同时发生。含帧边界 token 的区间重叠无法保证模型看到了具体细节。报告同时给出 DeltaS 换入前证据全无、部分、完整的题量。
- **时延**从预编码视频状态开始，统计至选项 logits。换入组包括首次问答、候选筛选、相应的排序或抽样、恢复 KV 和再次问答。共享步骤计入每个对应方法。各方法在同一 GPU 顺序执行，查询时间不含视频编码、视频接入和请求排队。GPU 峰值是每个窗口回放全部方法时的最大分配量。两条轨迹先后执行，CPU 归档按单条轨迹的 KV 张量统计，另需视觉特征和索引内存。
- **输出**包括逐视频检查点 `w90/`、`w11/`、`w44/`，最终的 `report.txt` 和详细的 `report.json`。逐题保留换入块编号、实际换入 token 和字节数、证据增减量、预测及 logits。

### OVO-S-Bench L2 长时视觉证据实验

[作者项目](https://github.com/InternLM/OVO-S-Bench) · [论文](https://arxiv.org/abs/2606.03890) · [ModelScope 数据](https://modelscope.cn/datasets/JoeLeelyf/OVO-S-Bench)

这组实验检验提问时仍能否找回已经离开短窗的空间和时间证据。使用 ModelScope 的 `ovo_s_bench.parquet`，按同一下标展开提问时间、证据区间和答案。L2 共 513 行、540 次提问。取「提问时间减证据结束时间严格大于 11 秒」的全部题目。以下是该版本实数，分组有包含关系。

| 证据结束距提问 | 视频 | 提问 | 需要的视频空间 |
|---|---:|---:|---:|
| 超过 11 秒 | 57 | 154 | 45.075 GiB |
| 超过 90 秒 | 36 | 77 | 19.853 GiB |

在服务器的 `qwen35-tf-fla` 环境中运行，需有 curl 和 FFmpeg。沿用本地 Qwen3.5-4B，默认使用 GPU 6 和 `/home/huangboran/jiasu/OVO-S-Bench`。可通过 `MODEL_DIR`、`CUDA_VISIBLE_DEVICES`、`OVOS_DIR` 覆盖。标注采用作者的 CC BY 4.0 许可，原视频沿用各来源的许可。

```bash
python -m pip install pyarrow
bash scripts/run_ovos.sh plan
bash scripts/run_ovos.sh download
CUDA_VISIBLE_DEVICES=6 bash scripts/run_ovos.sh run
cat results/ovos-l2/report.txt
```

- `plan` 仅取标注和文件清单。下载会校验固定版本的标注、清单、各视频大小和 SHA256，支持 .part 续传。已按官方目录下载过视频也可执行 `download`，会补齐清单和缺失项。之后 `check` 和 `run` 都在本地校验，模型读取也离线进行。
- `all` 一次完成下载、验证和评测。小规模试运行用 `bash scripts/run_ovos.sh all --videos 1 --out results/ovos-smoke`。只跑超 90 秒组用 `bash scripts/run_ovos.sh all --min-gap 90 --out results/ovos-far`。默认全量已包含这组，无需重复评测。
- 按视频大小从小到大运行。每个视频原子保存一个 JSON，含逐题时间、证据、选中块、命中、覆盖率、选项 logits 与预测。中途用 `bash scripts/run_ovos.sh report` 查看进度和部分统计。媒体不完整、解码失败或题量不符会明确报错。修复后重跑相同命令可复用已完成视频。更改参数或代码请换 `--out`。

#### 对照及解读

沿用 576×320 等比填边、1 FPS、两帧一块。第 i 帧的名义采样时刻为 i+0.5 秒（i 从 0 开始），只处理提问前的完整秒，最多舍去不足一秒的末尾。奇数秒提问用独立分支。检索在已完成且完全移出 11 秒窗口的全部历史块中进行，保留原始位置顺序。只对本题有效的 2 至 4 个选项字母比较首 token logits。这里的题目筛选、抽帧和评分是项目诊断协议，结果须与官方全榜分开看。

| 要回答的问题 | 对照 |
|---|---|
| H1 给出真实历史区间有用吗 | `text` 纯文本。重置全部状态后，`short` 看最近 11 秒，`long` 看最近 90 秒。`interval` 在 11 秒前增加标注区间内最多 79 个均匀分布的采样帧，`sampled` 增加同数量随机历史帧，允许随机命中。超过 90 秒的题优先比较后两者。 |
| H2 能找回相关时段吗 | `recent` 保留 GDN 及最近 11 秒 KV。`event` 按第一全注意力层的题干 Q 与历史块 K 的余弦相似度选 Top-3，`random` 选等量随机块。都替换最早的 6 帧 KV。命中指至少一帧落入标注区间，覆盖率按落入区间的不同帧数除以区间内采样帧总数计算。报告另给出从候选块中无放回随机抽样的理论命中率。 |
| H3 选中了时段后能否利用 | `oracle` 优先均匀取与标注区间重叠的块，不足时按检索排名补齐，保持相同 KV 预算。`event_reset`、`oracle_reset` 分别用相同的选中帧和剩余近期帧重新前向，重置 GDN 和 KV，保留帧间位置距离。它们与旧 KV 的差异同时包含 GDN、历史上下文和重算路径的影响。 |

仅标注对照使用证据时间选择内容，正确答案只参与计分。区间可能覆盖多种内容，尤其排序题可能需要多个片段，命中区间不保证看到关键细节。报告按视频聚类配对重采样 2,000 次，区间未作多重比较校正。子集较小，优先看效应量和区间。

主机按视频保存视觉特征和历史 KV，GPU 上保持短窗，重算对照最多 90 帧。最长前缀 4,351 帧，按 182 token/帧、每 token 32 KiB 全层 KV 估算，CPU KV 约 24.2 GiB，另需视觉特征与运行时内存。主存紧张可加 `--low-ram`，先确定检索结果，再重放视频流并只归档选中的 KV。两种模式均预编码图像，报告中的累计耗时包含全部对照组，不能当作线上单次请求延迟。

### LVBench 分层恢复实验

使用上轮 `results/lvbench-joint` 中 Eself-D 的原始目标行号。固定每题 96 个双帧块、每帧 44 行。需要上轮的 manifest.json 和 videos 目录，单独的 report.txt 不足以复现。

```bash
conda activate qwen35-tf-fla
CUDA_VISIBLE_DEVICES=6 bash scripts/run_lvbench_layers.sh
bash scripts/run_lvbench_layers.sh report
```

默认全量 103 视频、846 题，每个视频只接入一次。支持 `plan` 检查参考文件、`--videos 1` 试跑、原命令按视频断点续跑。用 `--reference` 和 `--out` 自定义目录。结果写入 `results/lvbench-layers/report.txt` 与 `report.json`。

- 保留原 DeltaS 7,935 行主流。回答时最后 N 个全注意力层只读取目标 8,448 行和前缀 3 行，其余全注意力层继续读取驻留缓存。N 取 8、6、4、3、2、1、0。逐题随机打乱分支顺序，按原位置组装 KV，分别构造因果掩码，GDN 与卷积用私有副本。
- 主比较为 8 层与后 4 层（L19、23、27、31），按视频配对重采样 4,000 次。0 层为仅驻留。检查相对上轮的驻留行变化、8 层和 0 层改选数。区间跨零不代表等效。冻结检索不验证仅用浅层查询或单次前向的可行性。
- 接入阶段只留存各题会用到的冷行，仍保留其全部层以支持对照。按需切出相应层后回传。报告分别列出预选归档实测、假设在线只归档后 N 层时的理论容量、实际回传量及读出耗时。准备时间包含回传，读出包含准备和回答前向，不含视频接入和上轮检索。
