"""
batch_layer_labeling.py - 利用 --batch-test 模式全面测试层功能

使用方法:
    python batch_layer_labeling.py [--model MODEL_PATH] [--name MODEL_NAME]

支持多模型、多token输入、自动检测层数。
exe 支持格式: "tok1 tok2 ... gen_steps" (最后一个数字是gen_steps)
"""

import json, subprocess, os, time, sys, argparse

DIR = os.path.dirname(__file__)
EXE = os.path.join(DIR, "infer_v4.exe")
DEFAULT_MODEL = os.path.join(os.path.dirname(DIR), "llm", "qwen2.5-7b-instruct-q4_k_m.gguf")
OUT_DIR = os.path.join(DIR, "layer_skip_results")
os.makedirs(OUT_DIR, exist_ok=True)

TEST_SEQUENCES = [
    ([311], 8, "tok=311"),
    ([500], 8, "tok=500"),
    ([1400], 8, "tok=1400"),
    ([311, 500], 8, "tok=311+500"),
]

GEN_STEPS = 8

def run_batch(token_ids, gen_steps, model_path):
    t0 = time.time()
    input_str = ' '.join(str(t) for t in token_ids) + f' {gen_steps}'
    cmd = f'echo "{input_str}" | "{EXE}" --model "{model_path}" --batch-test'
    proc = subprocess.run(
        cmd, shell=True,
        capture_output=True, text=True, timeout=1800,
        cwd=DIR
    )
    dt = time.time() - t0

    if proc.returncode != 0:
        if proc.stderr:
            print(f"  STDERR: {proc.stderr.strip()[:300]}", file=sys.stderr)
        return None, dt

    results = {}
    for line in proc.stdout.strip().split('\n'):
        if line in ("OK", "DONE"):
            continue
        if ':' not in line:
            continue
        label, tokens_str = line.split(':', 1)
        results[label] = [int(x) for x in tokens_str.split(',') if x.strip()]

    return results, dt


def compare_sequences(baseline, test):
    bl = min(len(baseline), len(test))
    match_count = sum(1 for i in range(bl) if baseline[i] == test[i])
    match_ratio = match_count / bl if bl else 0

    first_diff = -1
    for i in range(bl):
        if baseline[i] != test[i]:
            first_diff = i
            break

    return {"match": round(match_ratio, 4), "match_count": match_count,
            "first_diff": first_diff, "test_tokens": test}


def main():
    parser = argparse.ArgumentParser(description="Batch Layer Functional Labeling")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="GGUF model path")
    parser.add_argument("--name", default=None, help="Model name for output")
    args = parser.parse_args()

    model_name = args.name or os.path.splitext(os.path.basename(args.model))[0]

    all_results = {}
    total_start = time.time()

    print("=" * 60)
    print("Batch Layer Functional Labeling")
    print(f"Model: {args.model}")
    print(f"Model name: {model_name}")
    print(f"Sequences: {len(TEST_SEQUENCES)} | Gen steps: {GEN_STEPS}")
    print("=" * 60)

    for idx, (token_ids, gen_steps, desc) in enumerate(TEST_SEQUENCES):
        print(f"\n[{idx+1}/{len(TEST_SEQUENCES)}] {desc} gen={gen_steps} ...", flush=True)

        results, dt = run_batch(token_ids, gen_steps, args.model)

        if results is None:
            print(f"  FAILED after {dt:.0f}s")
            continue

        baseline = results.get("BASELINE", [])
        print(f"  Done in {dt:.0f}s | Baseline: {baseline}")

        key = desc
        entry = {"token_ids": token_ids, "description": desc,
                 "gen_steps": gen_steps, "baseline": baseline, "layers": {}}

        num_layers = len([k for k in results if k.startswith("SKIP")])
        for l in range(num_layers):
            sk = f"SKIP{l}"
            if sk in results:
                entry["layers"][str(l)] = compare_sequences(baseline, results[sk])

        all_results[key] = entry

    total_dt = time.time() - total_start

    out_path = os.path.join(OUT_DIR, f"batch_results_{model_name}.json")
    with open(out_path, 'w') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\n{'=' * 60}")
    print(f"Done! {total_dt:.0f}s total, saved to {out_path}")

    print(f"\n{'=' * 60}")
    print("PER-SEQUENCE SUMMARY")
    print(f"{'=' * 60}")

    for key, entry in all_results.items():
        bl = entry["baseline"]
        ly = entry["layers"]
        if not ly:
            continue
        avg_match = sum(d["match"] for d in ly.values()) / len(ly)

        sorted_l = sorted(ly.items(), key=lambda x: x[1]["match"], reverse=True)

        print(f"\n{key} | baseline={bl[:5]}... | avg_match={avg_match:.3f}")
        print(f"  Most redundant: L{sorted_l[0][0]} (match={sorted_l[0][1]['match']:.3f}), "
              f"L{sorted_l[1][0]} ({sorted_l[1][1]['match']:.3f}), "
              f"L{sorted_l[2][0]} ({sorted_l[2][1]['match']:.3f})")
        print(f"  Most critical:  L{sorted_l[-1][0]} (match={sorted_l[-1][1]['match']:.3f}), "
              f"L{sorted_l[-2][0]} ({sorted_l[-2][1]['match']:.3f}), "
              f"L{sorted_l[-3][0]} ({sorted_l[-3][1]['match']:.3f})")


if __name__ == "__main__":
    main()
