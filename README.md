# Mandelbrot Inference Engine

> 自定义 CUDA 推理引擎 - 在 GTX 1650 (4GB VRAM) 上运行 14B 模型
>
> **定 位**：这是一个极限工程实验和学习型开源项目，不是生产级推理方案。
> 配套的学习路径纪实见 [docs/JOURNEY.md](docs/JOURNEY.md)；
> **在线阅读网页版：[starrycyq.github.io/mandelbrot](https://starrycyq.github.io/mandelbrot/)**（带水墨插图与长卷动效，直接可读）。
> 完整踩坑记录见 [docs/ENGINEERING_JOURNAL.txt](docs/ENGINEERING_JOURNAL.txt)。

[![CI](https://github.com/starrycyq/mandelbrot/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/starrycyq/mandelbrot/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-12.0+-green.svg)](https://developer.nvidia.com/cuda-toolkit)
[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)

Mandelbrot 是一个**从零构建的 LLM 推理引擎**，专为低端 GPU 设计。

**核心实验结果**: 在 GTX 1650 (4GB VRAM) 上驱动 Qwen2.5-14B Q4_K_M 权重完成自回归生成，做到稳定不 OOM、21.8s/token。

---

## 项目特点

### 为什么写这个引擎？

**不是为了替代现有方案。** 同样的机器上，llama.cpp 以部分 offload 策略也能运行超显存模型（权重放内存、按需上卡），工程成熟度和速度都优于本项目。

写它的意义在于：不依赖任何推理框架，从 GGUF 解析、量化反演、GEMV kernel 到显存调度全部自己实现一遍之后，
“推理引擎才是模型能够正常运行的地基”这个认知才会从断言变成理解。

在这个前提下，引擎做到的事：
- 8.4GB 权重全部绕过 4GB 显存限制，通过 mmap + 分层调度稳定运行
- 三代架构迭代（逐层上传 → 异步双缓冲 → 静态分层+重叠），34s/tok → 21.8s/tok
- 一次完整记录的失败实验（V6 CUDA Graphs）和一条层跳过（early-exit 方向）的实验线

### 核心优化技术

1. **静态层预加载** - 8层永久驻留GPU，零传输开销
2. **分块Embedding** - 每次只传2.8KB，节省1.5GB显存
3. **完整LM head预加载** - 避免5次分块传输/token
4. **上传-计算重叠** - 隐藏PCIe传输延迟
5. **双缓冲异步** - CUDA stream并行

---

## 性能数据

| 版本 | 策略 | 性能 | 提升 |
|------|------|------|------|
| V4 | 逐层上传 | 34s/tok | baseline |
| V5 | 异步双缓冲 | 28.2s/tok | -17% |
| V7b | 静态层+完整LM | 23.9s/tok | -15% |
| **V7c** | **上传-计算重叠** | **21.8s/tok** | **-22.7%** |

**总提升**: 34s → 21.8s（减少12.2秒，提升36%）

**口径说明**: 以上均为单 token 生成耗时，测试环境 GTX 1650 + Qwen2.5-14B Q4_K_M，
batch_size=1、1024 context、不含 prefill；21.8s/token 意味着生成一段 100 token 的回答
需要约 36 分钟——这个速度没有实用价值，请按极限实验的性质理解这些数字。
与其比较性能，更有价值的是 `docs/ENGINEERING_JOURNAL.txt` 里各版本为什么快、为什么慢的完整分析。

---

## 目录结构

```
mandelbrot/
├── engine/              # 核心推理引擎
│   ├── infer_v7.cu      # 最新版本（推荐）
│   ├── infer_v5.cu      # 稳定备份
│   ├── build_infer.sh   # 编译脚本
│   └── README.md        # 引擎说明
│
├── tools/               # 用户工具
│   ├── chat_v3.py       # 交互式聊天
│   ├── bench_14b.py     # 基准测试
│   ├── download_models.py / download_14b.py
│   └── README.md        # 工具说明
│
├── experiments/         # 层跳过实验（脚本 + 说明）
│   ├── cross_model_analysis.py / plfd_theory.py / ...
│   └── README.md
│
├── layer_skip_results/  # 实验结果数据（6 份 JSON，跨 6 个模型）
│
├── archive/             # 历史版本（infer_v4.cu / infer_v6.cu）
│
├── docs/                # 文档
│   ├── ENGINEERING_JOURNAL.txt  # 工程日志（核心文档）
│   ├── JOURNEY.md               # 学习路径纪实（配 JOURNEY.html 网页版）
│   └── README.md
│
├── models/              # 模型权重目录（自行下载，gitignore）
├── tokenizer.json       # Qwen tokenizer
└── README.md            # 项目总览（本文件）
```

> 编译产物 `infer_v*.exe` 生成在项目根目录，不入库（见 .gitignore）。

---

## 快速开始

### 硬件要求

- **最低**: NVIDIA GTX 1650 (4GB VRAM)
- **推荐**: NVIDIA RTX 3060 (12GB VRAM)
- **测试环境**: GTX 1650 4GB, Windows 11, CUDA 12.x

### 依赖

- **CUDA Toolkit** 12.0+ (nvcc)
- **Visual Studio** 2022 (Windows, C++编译)
- **Python** 3.8+ (仅工具需要)
- **Git Bash** (Windows, 运行脚本)

### 1. 编译引擎

```bash
bash engine/build_infer.sh v7
```

编译后生成 `infer_v7.exe` 在项目根目录。

### 2. 下载模型

```bash
python tools/download_models.py   # 0.5B~3B + Llama-1B（小体积）
python tools/download_14b.py      # 14B 主模型（~8.3GB，走 hf-mirror）
```

下载到 `models/` 目录（gitignore 管理）。国内网络可自行替换为 ModelScope 源。

`tokenizer.json`（Qwen tokenizer，约 7MB）同样要求自备：从 Qwen2.5 任意仓库或
llama.cpp 的 GGUF 转换工具获取，放到项目根目录。

### 3. 启动聊天

```bash
python tools/chat_v3.py models/Qwen2.5-14B-Instruct-Q4_K_M.gguf
```

### 4. 基准测试

```bash
python tools/bench_14b.py
```

---

## 支持的模型

| 模型 | VRAM需求 | 性能 |
|------|----------|------|
| Qwen2.5-0.5B Q4_K_M | ~1GB | **~0.06s/tok（实测）** |
| Qwen2.5-1.5B Q4_K_M | ~2GB | **~0.24s/tok（实测）** |
| DeepSeek-R1-Distill-Qwen-1.5B Q4_K_M | ~2GB | **~0.22s/tok（实测）** |
| Qwen2.5-3B Q4_K_M | ~3GB | ~12s/tok（估算，待实测） |
| Qwen2.5-7B Q4_K_M | ~4GB | ~15s/tok |
| **Qwen2.5-14B Q4_K_M** | **4GB** | **21.8s/tok** |
| Llama-3.2-1B Q4_K_M | ~1GB | ~6s/tok（估算，待实测） |

> 注：0.5B~1.5B 小模型的权重可以全部常驻显存（静态层预加载），实测 0.06–0.24s/token；
> 3B 及以上接近或超过 4GB 卡容量，需要分层搬运，速度按层数和搬运量增长。
> 标"估算"的行是按旧版 7B/14B 数据外推的，未逐一实测（1.5B 两行已改为实测）。
> 注意 GGUF 的 token_embd 量化类型——官方 Qwen 仓库的 0.5B 文件 embedding 是 Q5_0，
> 旧于 v0.1.1 的引擎在该配置下会读错 embedding 行（已修复）。

---

## 支持的量化格式

| 格式 | 状态 |
|------|------|
| Q4_K_M（推荐） | ✓ 有专用 GEMV 内核 |
| Q6_K | ✓ |
| Q8_0 | ✓ |
| Q5_0 | ✓ |
| F32 | ✓（直接读） |

> 注：`gemv_q()` 只对 12（Q4_K）、14（Q6_K）、6（Q5_0）、8（Q8_0）做了分派，
> 其余类型（Q5_K、Q5_1、Q2_K、Q3_K 等）会落入 F32 直读分支——数据读错、输出乱码，
> 选模型时请认准上面四种。此前版本误写了 Q5_K_M 为支持格式，已更正。

---

## 架构说明

### V7 内存布局

```
GPU显存分配（4GB GTX 1650）:
├─ 静态层权重: 1396MB (8层)
├─ 动态层缓冲: 872MB (5层双缓冲)
├─ LM head: 639MB
├─ KV cache: 125MB (1024 tokens)
├─ Embedding行: 2.8KB (临时)
├─ 其他缓冲: 50MB
└─ 安全余量: 128MB
总计: ~3082MB（接近4GB极限）
```

### 关键优化

详见 `docs/ENGINEERING_JOURNAL.txt`

---

## 实验性功能

### 层跳过

跳过21%的层（10/48），性能提升10-15%，质量损失<5%

```bash
echo "311 20" | infer_v7.exe --model model.gguf --skip 12,14,16
```

详见 `experiments/README.md`

---

## 已知限制

- 仅在 **Windows** 上测试
- 编译需要 **Visual Studio 2022**
- 仅支持 **GGUF 格式**
- 仅支持 **单token推理** (batch_size=1)
- 上下文窗口限制: **1024 tokens** (受显存限制)

---

## 后续优化方向

1. **批处理架构** (需要更好显卡)
2. **动态层跳过** (根据token类型)
3. **KV cache压缩** (扩展上下文窗口)
4. **Kernel优化** (WMMA等)

详见 `docs/ENGINEERING_JOURNAL.txt`

---

## 文档导航

- **项目总览**: `README.md` (本文件)
- **学习纪实**（推荐先读）: `docs/JOURNEY.md` / 网页版 `docs/JOURNEY.html` —— 从本地部署、Kaggle、模型族谱到自研引擎的完整路径
- **工程日志**: `docs/ENGINEERING_JOURNAL.txt` —— V4→V7 全部 bug 与修复的一手记录
- **引擎说明**: `engine/README.md`
- **工具使用**: `tools/README.md`
- **实验数据**: `experiments/README.md` + `layer_skip_results/`
- **历史版本**: `archive/README.md`

---

## 开发方式

本项目由人类与 AI agent 结对开发：问题定义、约束判断和方向取舍由人完成，
编码与试错迭代由 agent 完成，关键决策（如 V6 的废弃、V7 的静态分层策略）共同复盘。
工程日志保留了完整的失败路径。详见 `docs/ENGINEERING_JOURNAL.txt` 与 `docs/JOURNEY.md` 附录 A。

---

## 许可证

MIT License - 详见 [LICENSE](LICENSE)

---

## 致谢

本项目受到以下工作启发：
- [llama.cpp](https://github.com/ggerganov/llama.cpp) - GGUF格式定义
- [Qwen2.5](https://github.com/QwenLM/Qwen2.5) - 模型架构参考

> AI生成
