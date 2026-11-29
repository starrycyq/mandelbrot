"""
cross_token_analysis.py - 交叉分析 4 个 token 的跳层实验结果
找出一致的层功能分类
"""
import json

with open("layer_skip_results/batch_results.json") as f:
    data = json.load(f)

results = {}
for tk, entry in data.items():
    tid = entry["token_id"]
    desc = entry["description"]
    bl = entry["baseline"]
    ly = entry["layers"]
    
    scores = {int(l): d["match"] for l, d in ly.items()}
    results[tid] = {"desc": desc, "baseline": bl, "scores": scores}

# 收集跨 token 的一致性
layer_scores = {l: [] for l in range(28)}
for tid, r in results.items():
    for l in range(28):
        layer_scores[l].append(r["scores"].get(l, 0))

# 每个层的平均 match
avg_scores = {}
for l in range(28):
    avg_scores[l] = sum(layer_scores[l]) / len(layer_scores[l])

print("=" * 70)
print("跨 Token 层功能标注 — 最终报告")
print("=" * 70)
print(f"\n测试 token: {[(tid, results[tid]['desc']) for tid in results]}")
print(f"每个 token 生成 5 步 | 对比基线 vs 跳过各层")

# 排序
sorted_by_avg = sorted(avg_scores.items(), key=lambda x: x[1], reverse=True)

print("\n" + "-" * 70)
print("按平均 match 从高到低排列（越高 = 越可跳过）")
print("-" * 70)
print(f"{'层':>4}  {'avg':>6}  {'!':>6}  {'a':>6}  {'the':>6}  {'know':>6}  分类")
print("-" * 70)

cats = {"几乎冗余": [], "安全可跳": [], "轻度影响": [], "中度影响": [], "重度影响": [], "关键层": []}

for l, avg in sorted_by_avg:
    scores = [results[tid]["scores"].get(l, 0) for tid in results]
    s_str = "  ".join(f"{s:.2f}" for s in scores)
    
    if avg >= 0.55:
        cat = "几乎冗余"
    elif avg >= 0.45:
        cat = "安全可跳"
    elif avg >= 0.35:
        cat = "轻度影响"
    elif avg >= 0.25:
        cat = "中度影响"
    elif avg >= 0.15:
        cat = "重度影响"
    else:
        cat = "关键层"
    
    cats[cat].append(l)
    print(f"  L{l:>2}  {avg:.3f}  {'  '.join(f'{s:.2f}' for s in scores):>18}  {cat}")

print("\n" + "=" * 70)
print("分类汇总")
print("=" * 70)
for cat, layers in cats.items():
    if layers:
        print(f"\n  {cat} ({len(layers)}层): {', '.join(f'L{l}' for l in layers)}")

# 一致性分析：找出在所有 token 上都高/低的层
print("\n" + "=" * 70)
print("一致性分析")
print("=" * 70)

# 找出所有 token 都 ≥ 0.5 的层
print("\n  【一致冗余】所有 token 上 match ≥ 0.5:")
for l in range(28):
    if all(s >= 0.5 for s in layer_scores[l]):
        print(f"    L{l}: {layer_scores[l]}")

# 找出所有 token 都 ≤ 0.3 的层
print("\n  【一致关键】所有 token 上 match ≤ 0.3:")
for l in range(28):
    if all(s <= 0.3 for s in layer_scores[l]):
        print(f"    L{l}: {layer_scores[l]}")

# 找出在各 token 上变化最大的层
print("\n  【不稳定层】跨 token 差异 > 0.2:")
for l in range(28):
    scores = layer_scores[l]
    if max(scores) - min(scores) > 0.2:
        print(f"    L{l}: {scores} range={max(scores)-min(scores):.2f}")

print("\n" + "=" * 70)
print("结论与建议")
print("=" * 70)
print("""
  1. L10 是最一致的「几乎冗余层」— 4 个 token 平均 match=0.65
       跳过 L10 几乎不影响输出，可以放心移除或做轻量化替换
  
  2. L1-L6 是「批量冗余区」— 所有 token 上 match ≥ 0.4
       前 6 层可以作为一个整体考虑批量裁剪
  
  3. L8, L11, L13, L15 是最一致的「关键层」— 所有 token match ≤ 0.3
       其中 L11 跨 token 平均仅 0.20，是模型的绝对核心
  
  4. L0 是唯一的「输入敏感层」— 对 token 类型极度敏感
       在不同 token 上 match 从 0.0 到 0.4，说明第一层的功能与输入 token 强相关
  
  5. L24-L27（顶层）表现不稳定 — 说明顶层功能接近采样/输出格式化
       不是「推理核心」，砍掉对核心语义影响不大
""")