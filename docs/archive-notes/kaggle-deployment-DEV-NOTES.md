# ACE-Step Kaggle 部署开发心得

## 项目目标

将 ACE-Step AI 音乐生成模型部署到 Kaggle Notebook，实现：
- **云端免费运行** - 利用 Kaggle 免费 GPU
- **一键生成** - 用户只需运行 Notebook
- **数据集复用** - 源码+模型打包，一次构建无限使用

---

## 架构设计

### 整体流程

```
┌─────────────────────────────────────────────────────────┐
│                    开发阶段                              │
├─────────────────────────────────────────────────────────┤
│  1. 克隆项目源码                                        │
│  2. 精简不必要的文件                                    │
│  3. 下载模型权重                                        │
│  4. 修改源码适配 Kaggle                                 │
│  5. 打包上传 Kaggle 数据集                              │
└─────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────┐
│                    使用阶段                              │
├─────────────────────────────────────────────────────────┤
│  1. 打开生产 Notebook                                   │
│  2. 挂载数据集                                          │
│  3. Run All                                             │
│  4. 下载生成的音乐                                      │
└─────────────────────────────────────────────────────────┘
```

### 数据集结构

```
ace-step-full-env-patched/
├── acestep/               # 源码 (已适配 Kaggle)
│   └── acestep/
│       └── core/...
├── checkpoints/           # 模型权重
└── ...
```

---

## 踩坑记录

### 坑1: GPU 兼容性问题

**问题**: P100 GPU 运行报错
```
RuntimeError: CUDA capability requirement not satisfied
```

**原因**: PyTorch 2.x 要求 compute capability ≥ 7.0，P100 只有 6.0

**解决**: 
- 在 Step 1 添加 GPU 检测
- 提示用户切换到 T4 GPU
- 自动记录 GPU 信息

```python
gpu_capability = torch.cuda.get_device_capability(0)
if gpu_capability[0] < 7:
    raise RuntimeError("P100 不兼容，请使用 T4 GPU")
```

---

### 坑2: T4 GPU float16 溢出

**问题**: T4 生成时 NaN/Inf 错误
```
Generation produced NaN or Inf latents
Float16 overflow on pre-Ampere GPU
```

**原因**: T4 (Turing 架构) 的 float16 计算不稳定

**解决**: 强制使用 float32
1. 添加环境变量 `ACESTEP_DTYPE=float32`
2. 修改源码 `init_service_orchestrator.py` 支持环境变量覆盖
3. 自动检测 Pre-Ampere GPU 并设置

```python
# 修改前
elif resolved_device == "cuda":
    if gpu_config.cuda_supports_bfloat16():
        self.dtype = torch.bfloat16
    else:
        self.dtype = torch.float16

# 修改后
elif resolved_device == "cuda":
    env_dtype = os.environ.get("ACESTEP_DTYPE", "").lower()
    if env_dtype == "float32":
        self.dtype = torch.float32
    elif gpu_config.cuda_supports_bfloat16():
        self.dtype = torch.bfloat16
    else:
        self.dtype = torch.float16
```

---

### 坑3: Kaggle 数据集只读

**问题**: 无法修改挂载的数据集文件
```
OSError: [Errno 30] Read-only file system
```

**尝试的方案**:
1. ❌ Monkey Patch - 只改了属性，模型权重还是 float16
2. ✅ 修改本地源码 → 重新打包数据集

**最终方案**: 在本地修改源码，打包上传为数据集

---

### 坑4: LLMHandler API 参数错误

**问题**: 
```
TypeError: LLMHandler.initialize() got an unexpected keyword argument 'model_path'
```

**原因**: API 参数名错误

**解决**: 
```python
# 错误
llm_handler.initialize(model_path=..., lm_model_path=...)

# 正确
llm_handler.initialize(checkpoint_dir=..., lm_model_path=...)
```

---

### 坑5: 依赖安装问题

**问题**: Kaggle 环境缺少依赖

**解决**: 
1. 创建 `requirements-kaggle.txt` 精简依赖
2. 在 Step 3 安装所有依赖
3. 确保 acestep 包在 sys.path 中

---

### 坑6: 路径配置问题

**问题**: Kaggle 数据集路径不固定

**原因**: Kaggle 数据集路径格式: `/kaggle/input/<username>/<dataset-name>/`

**解决**: 
1. 用 `!ls /kaggle/input/` 查看实际路径
2. 在 Notebook 开头配置路径
3. 不要硬编码路径

---

### 坑7: 模型权重下载慢

**问题**: 每次运行都要下载模型 (几 GB)

**解决**: 
- 模型权重打包到数据集
- 数据集挂载后直接使用
- **一次上传，无限使用**

---

## 最佳实践

### 1. 数据集构建

```
源码精简:
- 删除 .git/、__pycache__/、*.pyc
- 删除测试文件、文档
- 保留核心运行文件

模型打包:
- checkpoints/ 目录完整保留
- 包含所有模型权重
- 注意文件大小限制 (Kaggle 单文件 20GB)
```

### 2. Notebook 设计

```
结构清晰:
- 每个 Step 功能单一
- 用户可修改的部分标注
- 固定部分不要修改

错误处理:
- GPU 检测前置
- 路径检查
- 友好的错误提示
```

### 3. 版本管理

```
本地:
- 源码修改同步到本地仓库
- Notebook 变更要记录

Kaggle:
- 数据集版本管理
- Notebook 版本管理
```

---

## GPU 选型指南

| GPU | 架构 | 年代 | 兼容性 | dtype | 推荐度 |
|-----|------|------|--------|-------|--------|
| P100 | Pascal | 2016 | ❌ | - | 不用 |
| P4 | Pascal | 2016 | ❌ | - | 不用 |
| T4 | Turing | 2018 | ✅ | float32 | ⭐⭐⭐ |
| V100 | Volta | 2017 | ✅ | float32 | ⭐⭐ |
| A100 | Ampere | 2020 | ✅ | bfloat16 | ⭐⭐⭐⭐⭐ |

**结论**: Kaggle 免费用户用 T4，付费用户用 A100

---

## 项目精简清单

### 保留文件

```
acestep/
├── acestep/              # Python 包
│   ├── core/
│   ├── models/
│   ├── training/
│   ├── __init__.py
│   ├── handler.py
│   ├── inference.py
│   └── ...
├── cli.py
├── train.py
├── requirements-kaggle.txt
└── pyproject.toml
```

### 删除文件

```
.git/                     # Git 历史
__pycache__/              # 缓存
*.pyc                     # 编译文件
tests/                    # 测试
docs/                     # 文档
examples/                 # 示例
.*                        # 隐藏文件 (除了 .env.example)
```

---

## 后续优化方向

1. **批量生成优化** - 并行生成多首
2. **风格迁移** - cover 任务支持
3. **音频编辑** - repaint/lego 任务
4. **Web UI** - Gradio 界面
5. **API 接口** - FastAPI 服务

---

## 经验总结

### 成功的关键

1. **数据集复用** - 不重复下载模型
2. **GPU 兼容** - 自动检测和配置
3. **dtype 处理** - T4 用 float32
4. **路径灵活** - 不硬编码

### 可复用的模式

```
1. 源码 + 模型 → 数据集
2. 生产 Notebook → 用户使用
3. 本地修改 → 重新打包
```

### 适用于其他 AI 项目

- Stable Diffusion
- MusicGen
- AudioCraft
- 任何需要 GPU 的模型

---

*文档版本: 1.0*
*创建日期: 2026-04-11*
*作者: AI Assistant with human collaboration*
