# 架构设计

## 分层架构

```
用户接口层 (run.py, main.py)
    ↓
工作流层 (workflow.py)
    ↓
AI适配层 (llm_client.py)
    ↓
基础设施层 (identifier, prompt_builder, context_manager, gpu_manager, workspace_manager)
    ↓
生成层 (content_gen, image_gen, audio_gen, video_gen)
```

## 核心设计

### 1. AI适配层

```python
# 统一接口
llm_client.py
├── 本地模型 (llama-cpp)
│   └── Qwen2.5-7B (GGUF)
└── 云端API (api_client.py)
    ├── 通义千问 (DashScope)
    ├── DeepSeek
    ├── 智谱 (Zhipu)
    ├── Kimi (Moonshot)
    ├── MiniMax
    └── 火山引擎 (Ark)
```

**透明切换：** 上层代码无需修改，只需改 `config.py` 的 `LLM_MODE`

### 2. 标识符系统

解决LLM输出不稳定的问题：

```python
# LLM输出
<CARD>
<TITLE>标题</TITLE>
<CONTENT>内容</CONTENT>
</CARD>

# 自动解析
identifier.py → parse() → {"title": "标题", "content": "内容"}
```

### 3. 上下文管理

滑动窗口保持上下文连贯性：

```python
context_manager.py
├── 任务追踪 (TaskContext)
├── 滑动窗口 (最近3-5个卡片)
└── 消息历史 (Message History)
```

### 4. GPU管理

智能显存管理，避免冲突：

```python
gpu_manager.py
├── 加载LLM → 处理文本 → 卸载LLM
├── 加载SD → 生成图像 → 卸载SD
└── 强制清理显存 (torch.cuda.empty_cache)
```

## 数据流

### 完整流程

```
输入文本
  ↓
[LLM] 拆解章节 (split_content_to_chapters)
  ↓
[LLM] 拆解场景 (split_chapter_to_scenes)
  ↓
[LLM] 生成卡片内容 (generate_card)
  ↓
[SD Turbo] 生成图像 (batch_generate_images_for_cards)
  ↓
[Edge-TTS] 生成语音 (batch_generate_audio_for_cards)
  ↓
[FFmpeg] 合成视频 (create_video_from_cards)
  ↓
输出MP4
```

### 显存优化

```
Phase 1: LLM处理 (占用 ~4GB)
  ↓ 卸载LLM
Phase 2: SD生成 (占用 ~2GB)
  ↓ 卸载SD
Phase 3: Edge-TTS (不占显存)
  ↓
Phase 4: FFmpeg (不占显存)
```

## 扩展性

### 添加新API提供商

1. 在 `api_client.py` 添加新类：

```python
class MyAPIClient(BaseAPIClient):
    def call(self, prompt, ...):
        # 实现API调用
        pass
```

2. 在 `create_api_client()` 注册

3. 上层代码无需修改

### 添加新卡片类型

1. 在 `config.py` 添加类型配置
2. 在 `prompt_builder.py` 添加提示词模板
3. 自动支持

## 配置系统

```python
config.py
├── 模型路径 (LLM_PATH, SD_PATH, NLP_PATH)
├── LLM模式 (LLM_MODE = "local" / "qwen" / "deepseek" / ...)
├── API Keys (QWEN_API_KEY, DEEPSEEK_API_KEY, ...)
├── 工作区配置 (WORKSPACE_ROOT)
├── 卡片类型 (CARD_TYPES)
├── 风格前缀 (STYLE_PREFIXES)
└── 输出配置 (OUTPUT_CONFIG, VIDEO_CONFIG)
```

## 测试策略

```
tests/
├── unit/           # 单元测试
│   ├── test_identifier.py
│   ├── test_prompt_builder.py
│   └── test_api_client.py
├── integration/    # 集成测试
│   ├── test_workflow.py
│   └── test_novel_to_video.py
└── benchmarks/     # 性能测试
    ├── test_llm_speed.py
    └── test_image_speed.py
```
