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
