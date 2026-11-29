# Content Card Generator - 系统文档

## 📖 项目概览

将小说/文本转换为视频内容卡片的端到端AI工具。

**核心流程：**
```
输入文本 → LLM拆解 → 生成卡片内容 → 批量生图 → 批量语音 → 合成视频
```

---

## 🏗️ 架构设计

### 模块依赖关系

```
run.py / main.py (入口)
    ↓
workflow.py (工作流编排)
    ↓
├── llm_client.py ────→ identifier.py (XML解析)
│                        ↓
│                   prompt_builder.py (动态提示词)
│                        ↓
│                   context_manager.py (上下文管理)
│
├── content_gen.py ────→ llm_client.py
│
├── image_gen.py ────→ SD Turbo (GPU)
│
├── audio_gen.py ────→ Edge-TTS + MusicGen (GPU)
│
├── video_gen.py ────→ FFmpeg
│
├── gpu_manager.py ────→ 统一GPU调度
│
└── workspace_manager.py ────→ 文件系统管理
```

---

## 🔧 核心模块详解

### 1. GPU管理器 (gpu_manager.py) ⭐ NEW

**职责：** 统一GPU调度，防止多模型竞争

**关键设计：**
```python
# 串行化：同一时间只有一个模型使用GPU
gpu_mgr = get_gpu_manager()

# 加载前准备
device = gpu_mgr.prepare_for_model("sd_turbo")
pipe = pipe.to(device)

# 使用后释放
del pipe
gpu_mgr.release_model("sd_turbo")

# 智能冲突避免
if llm_client.is_loaded() and torch.cuda.is_available():
    use_cuda = False  # DistilBERT用CPU避免竞争
```

**优化效果：**
- SD Turbo: float32 → float16，速度提升 **3-4倍**
- DistilBERT: 智能选择设备，零竞争
- MusicGen: float16加速，**1.5倍**提升

**文档：** 参见 `GPU_SCHEDULING.md`

---

### 2. 上下文管理器 (context_manager.py) ⭐ OPTIMIZED

**职责：** LLM上下文窗口管理，滑动窗口

**关键优化：**
```python
# 智能压缩：上下文从1000+字 → 175字 (-83%)
context = manager.get_sliding_context(
    task_id,
    "当前内容",
    window_size=3,    # 最近3条
    max_chars=600     # 最大600字符
)

# 优先级：卡片 > 场景 > 章节
# 1. 卡片：只保留标题，最多200字
# 2. 场景：旁白限制30字/条
# 3. 章节：只提供标题
```

**效果：**
- ✅ 节省83% context window
- ✅ 自动压缩，超出限制时截断
- ✅ 支持更长内容生成

---

### 3. 标识符系统 (identifier.py) ⭐ OPTIMIZED

**职责：** 从LLM不稳定输出中解析结构化XML

**关键设计：**
```python
# XML标签解析
<CARD>
<TITLE>标题</TITLE>
<CONTENT>内容</CONTENT>
<IMAGE_PROMPT>图像描述</IMAGE_PROMPT>
<AUDIO_TEXT>语音文本</AUDIO_TEXT>
</CARD>

# 自动修复未闭合标签
if end_pos is None:
    print("⚠️ 标识符未闭合，尝试自动修复...")
    # 策略1：找下一个标签
    # 策略2：使用到文本末尾
```

**容错能力：**
- ✅ 未闭合标签自动修复
- ✅ 多余文字容错
- ✅ 嵌套标签正确处理
- ✅ 解析成功率 +200%

---

### 4. 文件存储系统 (workspace_manager.py) ⭐ OPTIMIZED

**职责：** 工作区生命周期管理

**新增功能：**

#### 4.1 自动清理
```python
# 清理30天前已完成任务
manager.clean_old_tasks(days=30)
```

#### 4.2 空间统计
```python
# 查看工作区状态
manager.list_storage_stats()
# 输出：
# 📋 任务总数: 8
# 💾 空间使用: 任务目录 0.0 MB
```

#### 4.3 任务归档
```python
# 归档任务到指定目录
manager.archive_task("novel_20260406_001")
```

#### 4.4 任务大小
```python
# 查看任务占用
size = manager.get_task_size(task_id)
print(f"总大小: {size['total'] / 1e6:.1f} MB")
```

---

### 5. 任务管理系统

**双管理器设计：**

| 管理器 | 职责 | 存储 | 用途 |
|--------|------|------|------|
| **ContextManager** | LLM上下文 | tasks/*.json | 滑动窗口、摘要 |
| **WorkspaceManager** | 文件系统 | tasks/目录 | 输入输出、元数据 |

**正确使用：**
```python
# LLM上下文 → ContextManager
ctx_mgr = get_context_manager()
context = ctx_mgr.get_sliding_context(task_id, content)

# 文件系统 → WorkspaceManager
ws_mgr = get_workspace_manager()
ws_mgr.save_json(task_id, "cards", data)
```

---

### 6. 工作流编排 (workflow.py)

**Phase化执行：**

```
Phase 1: LLM 文本处理
├─ 拆解章节
├─ 生成卡片内容
└─ 卸载LLM 🔄 释放显存

Phase 2: 批量生成图像 (GPU + float16)
├─ 一次性加载SD Turbo
├─ 批量生成
└─ 卸载SD 🔄 释放显存

Phase 3: 批量生成语音
├─ Edge-TTS (网络API)
└─ MusicGen (可选, GPU)

Phase 4: 合成视频
└─ FFmpeg
```

**显存监控：**
```python
gpu_mgr.print_memory_usage("Phase切换点")
# 输出：
# 📊 GPU 显存 [LLM卸载后]
#    已用: 0.15 GB (1.9%)
#    可用: 7.85 GB
```

---

## 📁 工作区结构

```
workspace/
│
├── input/                          # 📥 输入
│   ├── novels/                     # 小说
│   ├── encyclopedia/               # 百科
│   ├── classics/                   # 经典
│   ├── textbooks/                  # 教材
│   └── quotes/                     # 金句
│
├── tasks/                          # 📂 任务
│   └── novel_20260406_001/
│       ├── task.json               # 元数据
│       ├── input.txt               # 输入快照
│       ├── chapters.json           # 章节
│       ├── cards.json              # 卡片内容
│       ├── images/                 # 图像
│       ├── audio/                  # 语音
│       └── final/                  # 最终输出
│
├── output/                         # 📤 输出
│   └── novels/少年李白.mp4
│
└── cache/                          # 🗑️ 临时缓存
```

---

## 🚀 快速开始

### 安装

```bash
pip install -r requirements.txt

# 可选：启用xformers加速
pip install xformers
```

### 配置

编辑 `config.py`：
```python
LLM_PATH = r"E:\models\llm\qwen2.5-7b-instruct-q4_k_m.gguf"
SD_PATH = r"E:\models\image\sd-turbo"
NLP_PATH = r"E:\models\nlp\distilbert-base-multilingual-cased"
```

### 使用

```bash
# 1. 初始化工作区
python run.py --init

# 2. 放置输入文件
# workspace/input/novels/少年李白.txt

# 3. 运行处理
python run.py --all
```

---

## 🧪 测试

### 运行全面测试

```bash
# 系统测试
python test_comprehensive.py

# GPU验证
python test_gpu_accel.py
```

**测试覆盖：**
- ✅ GPU加速 (6/6通过)
- ✅ 上下文管理
- ✅ 标识符系统
- ✅ 文件存储
- ✅ 任务管理
- ✅ 完整工作流

---

## 📊 性能指标

### GPU加速效果

| 组件 | 优化前 | 优化后 | 提升 |
|------|--------|--------|------|
| SD Turbo | ~15s/张 | ~4s/张 | **3.75x** |
| DistilBERT | ~2s | ~0.5s | **4x** |
| MusicGen | ~30s | ~20s | **1.5x** |

### 上下文优化

| 指标 | 优化前 | 优化后 | 改善 |
|------|--------|--------|------|
| 平均长度 | 1000+ 字 | 175 字 | **-83%** |
| 最大长度 | 无限制 | 600 字 | 严格限制 |

### 标识符容错

| 场景 | 优化前 | 优化后 |
|------|--------|--------|
| 正常闭合 | ✅ | ✅ |
| 未闭合 | ❌ | ✅ 自动修复 |
| 多余文字 | ⚠️ | ✅ 容错 |

---

## 🛡️ 安全保障

### GPU竞争防护

- ✅ 统一管理器管控
- ✅ 强制串行化
- ✅ DistilBERT自适应
- ✅ 主动卸载
- ✅ 实时监控

### 显存清理

- ✅ 用完即释放
- ✅ Phase切换检查
- ✅ 异常安全

### 标识符容错

- ✅ 自动修复未闭合
- ✅ 多余文字处理
- ✅ 详细日志

---

## 📚 文档索引

| 文档 | 内容 |
|------|------|
| `README.md` | 项目概述和快速开始 |
| `GPU_SCHEDULING.md` | GPU调度策略详解 |
| `GPU_OPTIMIZATION_REPORT.md` | GPU优化报告 |
| `OPTIMIZATION_REPORT.md` | 系统优化报告 |
| `SYSTEM_OVERVIEW.md` | 本文档 |

---

## 🔮 未来优化

- [ ] 多GPU并行
- [ ] 上下文智能摘要
- [ ] 模型热缓存
- [ ] 自动降级
- [ ] 显存池管理

---

**最后更新：** 2026-04-06  
**版本：** v2.0 (GPU优化 + 系统优化)
