# User Tools

用户工具集，提供交互式聊天、基准测试、模型下载等功能。

## 工具列表

### chat_v3.py - 交互式聊天界面

**主要功能**: 提供用户友好的聊天交互界面

**使用方法**:
```bash
# 需要先编译引擎（返回上一级目录）
cd ..
bash engine/build_infer.sh v7

# 启动聊天
python tools/chat_v3.py models/Qwen2.5-14B-Instruct-Q4_K_M.gguf

# 或使用7B模型
python tools/chat_v3.py models/Qwen2.5-7b-instruct-q4_k_m.gguf
```

**特性**:
- 支持多轮对话
- 自动处理特殊token（<|im_start|>, <|im_end|>）
- 实时显示生成进度
- 支持自定义温度、top_k、top_p参数

**依赖**:
- `tokenizer.json` (需要在项目根目录)
- `tokenizers` Python库

---

### bench_14b.py - 14B模型基准测试

**主要功能**: 测试14B模型的prefill和生成速度

**使用方法**:
```bash
python tools/bench_14b.py
```

**输出**:
- Prefill时间（处理prompt）
- 生成时间（每个token）
- 总吞吐量
- 不同层跳过策略的对比

**配置**:
- 自动选择已编译的最新版本引擎（v7 → v5 → v4，可设 `MANDELBROT_ENGINE` 覆盖）
- 默认生成8个token
- 默认测试prompt: "你好，请介绍一下你自己"

---

### download_models.py - 模型下载工具

**主要功能**: 自动下载Qwen2.5系列模型

**使用方法**:
```bash
python tools/download_models.py
```

**支持的模型**:
- Qwen2.5-0.5B-Instruct
- Qwen2.5-1.5B-Instruct
- Qwen2.5-3B-Instruct
- Qwen2.5-7B-Instruct
- Qwen2.5-14B-Instruct

**量化格式**:
- Q4_K_M (推荐)
- Q5_K_M
- Q8_0

---

### download_14b.py - 14B模型专用下载

**主要功能**: 单独下载14B模型（较大，需要单独处理）

**使用方法**:
```bash
python tools/download_14b.py
```

---

### weight_tool.py - 权重分析工具

**主要功能**: 分析GGUF模型权重分布

**使用方法**:
```bash
python tools/weight_tool.py path/to/model.gguf
```

**输出**:
- 各层权重大小
- 总参数量
- 量化类型分布

---

### check_tensors.py - 张量检查工具

**主要功能**: 检查GGUF文件张量完整性

**使用方法**:
```bash
python tools/check_tensors.py path/to/model.gguf
```

**检查项**:
- 张量数量
- 张量名称
- 张量大小
- 张量类型

---

### gguf_prune.py - GGUF剪枝工具

**主要功能**: 实验性工具，用于剪枝GGUF模型

**使用方法**:
```bash
python tools/gguf_prune.py input.gguf output.gguf --layers 0,2,4
```

**警告**: 实验性功能，可能导致模型失效

---

## 依赖安装

```bash
pip install tokenizers
```

## 注意事项

1. **路径问题**: 大部分工具需要在项目根目录运行
2. **引擎编译**: 使用前需要先编译引擎（`bash engine/build_infer.sh v7`）
3. **tokenizer**: `tokenizer.json` 必须在项目根目录
4. **模型路径**: 默认模型路径是 `models/`，可根据需要修改

## 快速开始

```bash
# 1. 编译引擎
cd ..
bash engine/build_infer.sh v7

# 2. 下载模型（如果没有）
python tools/download_models.py

# 3. 启动聊天
python tools/chat_v3.py models/Qwen2.5-14B-Instruct-Q4_K_M.gguf

# 4. 运行基准测试
python tools/bench_14b.py
```

> AI生成
