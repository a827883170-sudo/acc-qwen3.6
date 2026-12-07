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

用实际存在的 MP4 替换示例路径。可用 `MODEL_DIR` 指定本地 checkpoint，用 `PYTHON_BIN` 指定解释器。无视频时使用合成 token。视频模式以每秒一帧、224×224 的图像块进行受控实验，固定绝对多模态位置并在最后追加同一个问题。四组复用相同视觉 embedding。显存峰值涵盖模型和保留的输入 embedding，计时从语言模型推理开始，包含记录摘要的开销，不含解码视频或视觉编码。

| 模式 | 窗口淘汰时的操作 |
|---|---|
| recompute | 从固定前缀和保留的块重新执行模型 |
| carry | 保留前缀 KV，移除过期块 KV，沿用递归状态 |
| scan | 在同样 KV 策略下从前缀状态和保留块的顺序仿射组合重建递归状态 |
| tree | 用环形槽位和线段树有序查询实现相同重建 |

`block_kl` 是每个块末尾下一个 token 分布相对重算基线的 KL（方向为重算到实验组）；`question_first_token_kl` 在同一问题末尾测量。保留块的卷积状态和 attention KV 沿用历史上下文。树实现使用 FP32 稠密矩阵，记录实际 GDN 核输入，以 PyTorch 逐 token 构造摘要，适合先验证正确性。增大窗口前先看 `peak_allocated_bytes`。4B 配置每个完整树节点的 FP32 摘要跨所有层约 96 MiB。

运行 `python -m unittest repro.test_affine` 对照 GDN 原生递推验证非零前缀和跨尾淘汰。CPU 小模型适合检查无淘汰时四组 logits 一致、淘汰后顺序与树的一致性。真实权重输出用于服务器端验证。当前实验覆盖状态重建和线段树消融；逐帧图像输入、绝对位置和 FP32 摘要均为本实现的实验设置。论文原文的 KV filling、官方视频预处理、答案准确率和性能表尚待复现。
