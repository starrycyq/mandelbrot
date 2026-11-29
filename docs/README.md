# Documentation

项目文档，包含工程日志、架构说明、性能分析等。

## 文档列表

### ENGINEERING_JOURNAL.txt - 工程日志

**最重要的文档**，记录整个开发过程：

**内容**:
- 架构演进（V4 → V5 → V7）
- 关键Bug调试过程
- 性能优化历程
- 实验结果记录
- 技术决策分析

**时间跨度**: 2026-05-29 ~ 2026-05-31 (3天开发冲刺)

**关键章节**:
1. V4 → V5架构演进
2. NaN Bug调试（最艰难的Bug）
3. Batch Prefill优化
4. 层跳过实验
5. V6失败尝试
6. V7最终优化

---

## 推荐阅读顺序

### 新用户

1. 先读项目总览 `../README.md`
2. 了解引擎架构 `../engine/README.md`
3. 学习使用工具 `../tools/README.md`

### 开发者

1. 详细阅读 `ENGINEERING_JOURNAL.txt`
2. 了解优化历程 `../archive/README.md`
3. 查看实验数据 `../experiments/README.md`

---

## ENGINEERING_JOURNAL.txt 精选

### 关键突破

#### 1. 异步双缓冲（V5）
```
问题: V4逐层上传太慢（34s/tok）
解决: 双缓冲 + 异步上传
效果: 28.2s/tok（提升17%）
```

#### 2. NaN Bug调试
```
症状: >=5 tokens时输出全变成PAD
根因: 异步上传流与计算流竞态
解决: CUDA Event同步
耗时: 最艰难的Bug，调试时间最长
```

#### 3. 静态层预加载（V7）
```
问题: 每次都要重复传输基础层
解决: 8层永久驻留GPU
效果: 零传输开销
```

#### 4. 上传-计算重叠（V7）
```
问题: 上传等待浪费时间
解决: 上传下一批与计算当前批并行
效果: 完全隐藏PCIe延迟
```

---

### 失败经验

#### V6分块LM head
```
尝试: 分块上传LM head（每次144行）
问题: 每token需要5次传输
结果: 反而更慢（25s → 28s）
教训: 分块不总是有效，需要权衡
```

---

## 技术细节

### CUDA优化

- Stream并行（s_copy vs 默认流）
- Event同步（ev_upload, ev_free）
- 异步传输（cudaMemcpyAsync）
- 内存管理（静态层 vs 动态层）

### 内存布局

详见 `../engine/README.md` 的内存布局章节

---

## 性能数据

| 版本 | 性能 | 提升 | 关键优化 |
|------|------|------|----------|
| V4 | 34s/tok | baseline | 逐层上传 |
| V5 | 28.2s/tok | -17% | 双缓冲 |
| V6 | 25-28s/tok | 失败 | 分块LM head |
| V7b | 23.9s/tok | -15% | 静态层 |
| V7c | 21.8s/tok | -22.7% | 上传-计算重叠 |

---

## 后续优化方向

详见 `ENGINEERING_JOURNAL.txt` 末尾章节：

1. 增加静态层比例
2. Kernel优化（WMMA）
3. 批处理架构（需要更好显卡）
4. 动态层跳过
5. KV cache压缩

---

## 如何贡献

如果你想继续优化：

1. 先读 `ENGINEERING_JOURNAL.txt` 了解历史
2. 查看 `../experiments/` 的实验数据
3. 参考 `../archive/` 的失败经验
4. 在 `../engine/` 基础上改进

---

## 文档维护

- `ENGINEERING_JOURNAL.txt` 是核心文档，保持更新
- 各模块README.md保持简洁
- 项目总览 `../README.md` 保持最新

---

## 快速导航

- **项目总览**: `../README.md`
- **引擎说明**: `../engine/README.md`
- **工具使用**: `../tools/README.md`
- **实验数据**: `../experiments/README.md`
- **历史版本**: `../archive/README.md`