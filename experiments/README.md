# Experiments

实验数据和测试脚本，记录各种优化尝试和验证过程。

## 实验列表

### 层跳过实验

#### test_skip_quality.py
**目的**: 验证层跳过对输出质量的影响

**方法**:
- 对比完整模型 vs 跳过不同层组合
- 测试不同类型的prompt（问答、翻译、推理）
- 评估输出连贯性和准确性

**结论**: 跳过21%的层（10/48）对质量影响最小

---

#### test_skip_chat.py
**目的**: 测试层跳过在聊天场景的效果

**方法**:
- 多轮对话测试
- 不同层跳过策略对比
- 用户感知评估

**结论**: 在聊天场景下，层跳过效果良好

---

#### test_skip_robustness.py
**目的**: 测试层跳过的鲁棒性

**方法**:
- 不同模型大小测试（7B, 14B）
- 不同量化格式测试（Q4, Q5, Q8）
- 不同prompt长度测试

**结论**: 层跳过策略在不同配置下稳定有效

---

### 跨模型分析

#### cross_model_analysis.py
**目的**: 分析不同模型的层跳过效果

**测试模型**:
- Qwen2.5-0.5B
- Qwen2.5-1.5B
- Qwen2.5-3B
- Qwen2.5-7B
- Qwen2.5-14B
- Llama-3.2-1B

**输出**: `../layer_skip_results/` 目录下的JSON文件

---

#### cross_token_analysis.py
**目的**: 分析不同token的层跳过效果

**方法**:
- 测试不同token位置（开头、中间、结尾）
- 分析层跳过对不同token的影响
- 寻找最优跳过策略

---

### 其他实验

#### batch_layer_labeling.py
**目的**: 批量标注层的重要性

**方法**:
- 自动化测试所有层组合
- 生成层重要性评分
- 推荐最优跳过策略

---

#### experiment_report.py
**目的**: 生成实验报告

**输出**: 整合所有实验数据，生成综合报告

---

#### plfd_theory.py
**目的**: PLFD（Progressive Layer Freezing and Dropping）理论探索

**内容**: 实验性理论分析，探索更高级的层管理策略

---

## 实验结果

所有实验结果存储在 `../layer_skip_results/` 目录：

- `batch_results.json` - 14B模型完整结果
- `batch_results_Qwen2.5-0.5B-Q4KM.json` - 0.5B模型结果
- `batch_results_Qwen2.5-1.5B-Q4KM.json` - 1.5B模型结果
- `batch_results_Qwen2.5-3B-Q4KM.json` - 3B模型结果
- `batch_results_Qwen2.5-7B-Fused.json` - 7B模型结果
- `batch_results_Llama-3.2-1B-Q4KM.json` - Llama结果

---

## 关键发现

### 1. 层跳过策略
- **最优跳过比例**: 21% (10/48层)
- **推荐跳过层**: 中间层（12, 14, 16, 18, 20等）
- **避免跳过**: 首尾层（影响太大）

### 2. 性能提升
- **速度提升**: ~10-15%（跳过21%层）
- **质量损失**: <5%（可接受范围）

### 3. 模型差异
- **小模型**: 层跳过效果更明显（层数少）
- **大模型**: 层跳过需要更谨慎（层数多）

---

## 使用方法

```bash
# 运行层跳过质量测试
cd ..
python experiments/test_skip_quality.py

# 运行跨模型分析
python experiments/cross_model_analysis.py

# 生成实验报告
python experiments/experiment_report.py
```

**注意**: 大部分实验需要先编译引擎并下载模型

---

## 实验价值

这些实验记录了：
- ✅ 成功的优化策略（层跳过）
- ✅ 失败的尝试（部分策略效果不佳）
- ✅ 理论探索（PLFD等）
- ✅ 数据支撑（所有结论有实验数据）

为后续优化提供参考和经验。

---

## 后续研究方向

1. **动态层跳过**: 根据token类型动态调整跳过策略
2. **层重要性预测**: 预测哪些层可以跳过
3. **自适应策略**: 根据GPU负载自动调整
4. **批处理优化**: 多请求并行处理（需要更好显卡）

详见 `../docs/ENGINEERING_JOURNAL.txt`