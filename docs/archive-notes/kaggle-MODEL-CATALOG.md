# Kaggle 生产资产目录

> 最后更新: 2026-04-13

---

## 📊 数据集状态总览

| 数据集 | 大小 | 用途 |
|--------|------|------|
| animatediff-motion-adapter | ~1.6GB | AnimateDiff 核心 |
| animatediff-motion-lora-pan | ~300MB | 镜头效果 LoRA |
| sd15-realisticvision | ~4GB | SD1.5 写实风格 |
| toonyou-beta6 | ~2.5GB | SD1.5 动漫风格 |
| epicrealism | ~5GB | SD1.5 超写实 |
| majicmix | ~5GB | SD1.5 写实人像 |
| wan21-vace-1-3b | ~17GB | Wan2.1 视频生成 |
| ace-step-patch | ~15GB | ACE-Step 音乐生成 |
| sdlk-tiny | ~19GB | SDXL 基础模型 |
| sdxl-refiner | ~14GB | SDXL 精炼器 |

---

## 🎬 场景化 Notebook (推荐使用)

### 📸 图像生成

#### SD1.5 系列
**人像系列 `portraits/`**
| Notebook | 用途 | 数据集 |
|----------|------|--------|
| `anime-avatar.ipynb` | 动漫头像生成 | toonyou-beta6 |
| `realistic-portrait.ipynb` | 写真人像生成 | epicrealism / majicmix / sd15-realisticvision |

**场景系列 `scenes/`**
| Notebook | 用途 | 数据集 |
|----------|------|--------|
| `landscape-nature.ipynb` | 自然风景生成 | sd15-realisticvision / epicrealism |
| `cityscape-night.ipynb` | 城市夜景生成 | sd15-realisticvision |
| `fantasy-world.ipynb` | 奇幻世界生成 | toonyou-beta6 / sd15-realisticvision |

**社交媒体系列 `social-media/`**
| Notebook | 用途 | 数据集 |
|----------|------|--------|
| `xiaohongshu-cover.ipynb` | 小红书封面 | toonyou-beta6 / sd15-realisticvision |
| `douyin-cover.ipynb` | 抖音封面 | toonyou-beta6 / sd15-realisticvision |
| `wechat-article.ipynb` | 公众号配图 | sd15-realisticvision |
| `ecommerce-product.ipynb` | 电商产品图 | sd15-realisticvision |

#### SDXL 系列
**人像系列 `portraits/`**
| Notebook | 用途 | 数据集 |
|----------|------|--------|
| `sdxl-portrait.ipynb` | SDXL 人像生成 | sdlk-tiny (+ sdxl-refiner) |

**场景系列 `scenes/`**
| Notebook | 用途 | 数据集 |
|----------|------|--------|
| `sdxl-landscape.ipynb` | SDXL 风景生成 | sdlk-tiny (+ sdxl-refiner) |
| `sdxl-fantasy.ipynb` | SDXL 奇幻场景 | sdlk-tiny (+ sdxl-refiner) |

**社交媒体系列 `social-media/`**
| Notebook | 用途 | 数据集 |
|----------|------|--------|
| `sdxl-xiaohongshu.ipynb` | SDXL 小红书封面 | sdlk-tiny (+ sdxl-refiner) |
| `sdxl-douyin.ipynb` | SDXL 抖音封面 | sdlk-tiny (+ sdxl-refiner) |

### 🎬 视频生成

#### 自然场景 `nature-scenes/`
| Notebook | 用途 | 数据集 |
|----------|------|--------|
| `nature-landscape.ipynb` | 自然风光视频 | animatediff-motion-adapter + sd15-realisticvision |

#### 社交媒体 `social-media/`
| Notebook | 用途 | 数据集 |
|----------|------|--------|
| `background-loop.ipynb` | 视频背景循环 | animatediff-motion-adapter + toonyou/sd15 |

### 🎵 音乐生成

#### 场景系列 `scenes/`
| Notebook | 用途 | 数据集 |
|----------|------|--------|
| `video-bgm.ipynb` | 视频配乐生成 | ace-step-patch |
| `song-with-lyrics.ipynb` | 带歌词歌曲 | ace-step-patch |
| `style-music.ipynb` | 风格音乐生成 | ace-step-patch |

---

## 🎬 通用 Notebook (高级用户)

### 1. AnimateDiff 视频生成
**路径**: `projects/visual/video-generation/animatediff/notebooks/prod/animatediff-production.ipynb`

**功能**: Motion Adapter + 4种风格 + Motion LoRA + 批量生成

### 2. SD1.5 图像生成
**路径**: `projects/visual/image-generation/sd15/notebooks/prod/sd15-production.ipynb`

**功能**: 4种模型 + 文生图/图生图 + 场景模板 + 批量生成

### 3. SDXL 图像生成
**路径**: `projects/visual/image-generation/sdxl/notebooks/prod/sdxl-production.ipynb`

**功能**: 基础模型 + 精炼器 + 高质量生成 + 场景模板

### 4. Wan2.1 视频生成
**路径**: `projects/visual/video-generation/wan2.1/notebooks/prod/wan2.1-production-diffusers.ipynb`

**功能**: vace-1.3b + Group Offloading + 7个场景模板

### 5. ACE-Step 音乐生成
**路径**: `projects/audio/music-generation/ace-step/notebooks/prod/ace-step-production.ipynb`

**功能**: text2music / cover / repaint / lego / extract / complete

---

## 📁 数据集路径

```
/kaggle/input/datasets/starryyikaishi/
├── animatediff-motion-adapter/animatediff-motion-adapter/
├── animatediff-motion-lora-pan/
├── sd15-realisticvision/sd15-realistic-vision/
├── toonyou-beta6/models/Stable-diffusion/toonyou_beta6/
├── epicrealism/models/Stable-diffusion/epicrealism/
├── majicmix/models/Stable-diffusion/majicmix/
├── wan21-vace-1-3b/wan21-vace-1.3b/
├── ace-step-patch/ace-step-full-env-patched/
├── sdlk-tiny/sdxl-complete/                    # SDXL 基础模型
└── sdxl-refiner/sdxl-refiner/sdxl-refiner/     # SDXL 精炼器
```

---

## 🔧 加载代码模板

### AnimateDiff
```python
from diffusers import AnimateDiffPipeline, MotionAdapter

adapter = MotionAdapter.from_pretrained(
    "/kaggle/input/starryyikaishi/animatediff-motion-adapter/animatediff-motion-adapter",
    torch_dtype=torch.float16
)

pipe = AnimateDiffPipeline.from_pretrained(
    "/kaggle/input/starryyikaishi/toonyou-beta6/models/Stable-diffusion/toonyou_beta6",
    motion_adapter=adapter,
    torch_dtype=torch.float16
)
```

### SD1.5 (diffusers 格式)
```python
from diffusers import StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_pretrained(
    "/kaggle/input/starryyikaishi/epicrealism/models/Stable-diffusion/epicrealism",
    torch_dtype=torch.float16
)
```

### SD1.5 (单文件格式)
```python
import glob
from diffusers import StableDiffusionPipeline

path = "/kaggle/input/starryyikaishi/sd15-realisticvision/sd15-realistic-vision"
safetensors = glob.glob(f"{path}/*.safetensors")[0]

pipe = StableDiffusionPipeline.from_single_file(
    safetensors,
    torch_dtype=torch.float16
)
```

### Wan2.1
```python
from diffusers import WanPipeline, AutoModel

vae = AutoModel.from_pretrained(
    "/kaggle/input/datasets/starryyikaishi/wan21-vace-1-3b/wan21-vace-1.3b",
    subfolder="vae",
    torch_dtype=torch.float32
)

pipe = WanPipeline.from_pretrained(
    "/kaggle/input/datasets/starryyikaishi/wan21-vace-1-3b/wan21-vace-1.3b",
    vae=vae,
    torch_dtype=torch.float16
)
```

### SDXL 基础模型
```python
from diffusers import StableDiffusionXLPipeline
import torch

pipe = StableDiffusionXLPipeline.from_pretrained(
    "/kaggle/input/datasets/starryyikaishi/sdlk-tiny/sdxl-complete",
    torch_dtype=torch.float16,
    use_safetensors=True
).to("cuda")
```

### SDXL 基础模型 + 精炼器
```python
from diffusers import StableDiffusionXLPipeline, StableDiffusionXLImg2ImgPipeline
import torch

# 基础模型
base = StableDiffusionXLPipeline.from_pretrained(
    "/kaggle/input/datasets/starryyikaishi/sdlk-tiny/sdxl-complete",
    torch_dtype=torch.float16
).to("cuda")

# 精炼器
refiner = StableDiffusionXLImg2ImgPipeline.from_pretrained(
    "/kaggle/input/datasets/starryyikaishi/sdxl-refiner/sdxl-refiner-complete/sdxl-refiner-complete/sdxl-refiner",
    torch_dtype=torch.float16
).to("cuda")

# 使用流程
image = base(prompt="A beautiful landscape").images[0]
refined_image = refiner(prompt="A beautiful landscape", image=image).images[0]
```

---

## 📋 CLI 命令

```bash
# 推送 notebook
kaggle kernels push -p ./notebook-dir

# 列出数据集
kaggle datasets list -u starryyikaishi
```

---

## 📐 Notebook 设计规范

每个场景化 Notebook 遵循统一结构：

```markdown
# [场景名称]

## 📦 需要挂载的数据集
- 数据集名称 + 挂载方法

## ⚙️ 参数配置（用户只需改这里）
- 下拉选择、滑块、文本输入

## 后续 Cell（固定代码）
1. 环境检查
2. 数据集检查
3. 加载模型
4. 生成内容
5. 输出汇总
```

**参数表单化**: 使用 `# @param` 注释，用户无需修改代码，直接在表单中配置参数。