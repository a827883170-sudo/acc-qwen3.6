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
