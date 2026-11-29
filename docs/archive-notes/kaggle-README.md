# Kaggle AI 项目工作区

本仓库管理多个 Kaggle AI 项目，统一组织结构，便于维护和复用。

---

## 目录结构

```
E:\Projects\kaggle\
├── config\                         # Kaggle 配置
│   └── kaggle.json                 # API Token
│
├── projects\                       # 所有项目
│   ├── ace-step\                   # ACE-Step 音乐生成
│   │   ├── src\                    # 源码
│   │   ├── notebooks\              # Notebook
│   │   │   ├── dev\                # 开发/构建
│   │   │   │   ├── build-env.ipynb
│   │   │   │   └── patch-dataset.ipynb
│   │   │   └── prod\               # 生产
│   │   │       └── production.ipynb
│   │   ├── docs\                   # 文档
│   │   │   ├── GUIDE.md
│   │   │   └── DEV-NOTES.md
│   │   └── output\                 # 输出
│   │
│   └── production-bench\           # 生产测评
│       └── ...
│
└── README.md                       # 本文件
```

---

## 项目列表

| 项目 | 说明 | 状态 |
|------|------|------|
| [ace-step](projects/ace-step/) | AI 音乐生成 | ✅ 完成 |
| [production-bench](projects/production-bench/) | 生产测评 | ✅ 完成 |

---

## 快速开始

### 1. 配置 Kaggle API

```bash
# 将 kaggle.json 放到 config/ 目录
cp ~/Downloads/kaggle.json config/
```

### 2. 使用项目

每个项目的生产 Notebook 在 `notebooks/prod/` 目录：

1. 打开 `projects/<project>/notebooks/prod/*.ipynb`
2. 上传到 Kaggle
3. 设置 GPU 加速
4. 挂载对应数据集
5. Run All

---

## 项目模板

新建项目遵循以下结构：

```
projects/<project-name>/
├── src\                    # 源码 (可选)
├── notebooks\
│   ├── dev\                # 开发/构建 Notebook
│   └── prod\               # 生产 Notebook
├── docs\                   # 文档
└── output\                 # 输出
```

---

## 开发流程

```
1. 本地开发/调试     → notebooks/dev/
2. 打包数据集        → 上传 Kaggle Dataset
3. 创建生产 Notebook → notebooks/prod/
4. 测试验证
5. 归档文档          → docs/
```

---

## 常用命令

### Kaggle CLI

```bash
# 上传数据集
kaggle datasets version -p ./dataset -m "update"

# 上传 Notebook
kaggle kernels push -p ./notebook

# 列出数据集
kaggle datasets list --user <username>
```

### 项目管理

```bash
# 查看项目结构
tree projects/<name> -L 2

# 清理输出
rm -rf projects/<name>/output/*
```

---

## 相关链接

- [Kaggle](https://www.kaggle.com/)
- [Kaggle API 文档](https://github.com/Kaggle/kaggle-api)

---

*最后更新: 2026-04-11*
