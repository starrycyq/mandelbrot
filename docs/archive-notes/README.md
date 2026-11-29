# 存档说明：删除前的取证

2026 年 11 月 29 日，我把 `E:\models` 下 14.56GB 的模型权重和四个项目删掉，只留 `mandelbrot`。
删之前，把那些目录里**无法从代码复原的文本证据**抄了一份放在这里。

二进制权重、可执行文件、缓存、站点资源都没有保留——它们删掉就删掉了，这里只留记录。

## 内容

| 文件 | 原位置 | 它记着什么 |
|---|---|---|
| `disk-manifest.txt` | 全部待删目录 | 删除前 715 个文件、14.56GB 的完整清单（路径 / 字节 / 修改时间） |
| `kaggle-deployment-DEV-NOTES.md` | `projects/kaggle/DEV-NOTES.md` | Kaggle 部署的七个坑（正文第四章只用了其中四个） |
| `kaggle-MODEL-CATALOG.md` | `projects/kaggle/MODEL-CATALOG.md` | 跑过的模型清单与用途 |
| `kaggle-README.md` | `projects/kaggle/README.md` | 那个工作区的组织方式 |
| `bench-blind-test-TEST_RESULTS.md` | `projects/kaggle/.../production-bench/TEST_RESULTS.md` | 第五章盲测的原始记录（六个模型的回答，正文只摘了一部分） |
| `card-generator-SYSTEM_OVERVIEW.md` | `projects/content-card-generator/docs/` | 小说转视频流水线的系统总览 |
| `card-generator-ARCHITECTURE.md` | 同上 | 分层与模块边界 |
| `card-generator-OPTIMIZATION_REPORT.md` | 同上 | 性能与上下文预算的优化记录（第七章 175 字的来源） |
| `photo-restoration-weights.txt` | `.../photo-restoration-toolkit/models/` | 13 个模型族、74 个权重文件的实测体积（正文第六章表格的来源） |
| `modelscope-records.txt` | `llm/`、`image/`、`audio/`、`nlp/` | 那几份 `.msc` / `.mv` 校验文件的原始内容（§3.4 引用过） |

两点说明：

- `projects/kaggle/.../ace-step/docs/DEV-NOTES.md` 与 `projects/kaggle/DEV-NOTES.md` 是**同一份文件**（MD5 相同），只留了一份。
- 原始 `kaggle.json` 已移出待删目录，单独放在 `E:\models\kaggle.json`，**没有**复制进本仓库——里面有明文凭据，不能进版本库。

> AI生成
