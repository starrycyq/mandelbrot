# Mandelbrot Inference Engine

核心推理引擎，包含所有优化版本。

## 版本说明

### V7 (推荐)
- **文件**: `infer_v7.cu`
- **状态**: 最新生产版本
- **性能**: 21.8s/token (14B Q4_K_M, GTX 1650)
- **特性**:
  - 静态层预加载（8层常驻GPU）
  - 分块Embedding（每次只传2.8KB）
  - 完整LM head预加载（避免分块传输）
  - 上传-计算重叠优化
  - 双缓冲异步传输

### V5 (稳定备份)
- **文件**: `infer_v5.cu`
- **状态**: 稳定备份版本
- **性能**: 28.2s/token (14B Q4_K_M, GTX 1650)
- **特性**:
  - 异步双缓冲
  - Batch Prefill优化
  - 基础层跳过支持

## 编译

使用 `build_infer.sh` 编译不同版本：

```bash
# 编译V7
bash build_infer.sh v7

# 编译V5
bash build_infer.sh v5

# 编译V4（历史版本）
bash build_infer.sh v4
```

编译后的可执行文件会生成在项目根目录。

## 使用

### 基本用法

```bash
# 交互式聊天（需要返回上一级目录）
cd ..
python tools/chat_v3.py models/Qwen2.5-14B-Instruct-Q4_K_M.gguf

# 基准测试
python tools/bench_14b.py

# 命令行推理
echo "311 20" | infer_v7.exe --model models/Qwen2.5-14B-Instruct-Q4_K_M.gguf
```

### 高级选项

```bash
# 层跳过测试
echo "311 500 8" | infer_v7.exe --model model.gguf --batch-test

# 跳过特定层
echo "311 20" | infer_v7.exe --model model.gguf --skip 12,14,16

# Pipe模式（用于脚本）
infer_v7.exe --pipe --model model.gguf
```

## 架构特点

### V7核心优化

1. **静态层预加载**
   - 8个基础层永久驻留GPU（1396MB）
   - 零传输开销，直接计算
   - 占总层数的62%（8/13）

2. **分块Embedding**
   - 每次只上传当前token的embedding行（~2.8KB）
   - 节省完整embedding表内存（~1.5GB）
   - PCIe传输开销极小

3. **完整LM head预加载**
   - output.weight完整加载到GPU（639MB）
   - 避免每token的5次分块传输
   - GEMV直接在GPU上完成

4. **上传-计算重叠**
   - 下一批权重上传与当前层计算并行
   - 隐藏PCIe传输延迟（~28ms）
   - 计算时间~1200ms，上传完全隐藏

5. **双缓冲异步**
   - 两个缓冲区交替用于计算和上传
   - CUDA stream并行
   - Event同步避免竞态

### 内存布局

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

## 性能对比

| 版本 | 策略 | 性能 | 提升 |
|------|------|------|------|
| V5 | 异步双缓冲 | 28.2s/tok | baseline |
| V7b | 静态层+完整LM | 23.9s/tok | -15% |
| V7c | +上传-计算重叠 | 21.8s/tok | -22.7% |

## 支持的模型

- Qwen2.5 (0.5B/1.5B/3B/7B/14B)
- Llama-3.2 (1B)
- 其他GGUF格式模型（需适配）

## 支持的量化格式

- Q4_K_M (推荐)
- Q5_K_M
- Q6_K
- Q8_0

## 硬件要求

- **最低**: GTX 1650 (4GB VRAM) - 可运行14B Q4_K_M
- **推荐**: RTX 3060 (12GB VRAM) - 更快性能，更长上下文
- **理想**: RTX 4090 (24GB VRAM) - 全静态加载，API级别速度

## 技术细节

详见 `../docs/ENGINEERING_JOURNAL.txt`

> AI生成
