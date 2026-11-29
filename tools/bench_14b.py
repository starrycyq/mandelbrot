"""14B benchmark: measure prefill + generation speed across skip strategies"""
import subprocess, sys, os, json, time
from tokenizers import Tokenizer, models, pre_tokenizers, decoders

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

def _find_engine():
    """按新版优先在项目根目录找已编译引擎；可用 MANDELBROT_ENGINE 指定。"""
    cands = [os.environ.get('MANDELBROT_ENGINE')]
    for ver in ('v7', 'v5', 'v4'):
        cands.append(os.path.join(ROOT, 'infer_%s.exe' % ver))
    for p in cands:
        if p and os.path.exists(p):
            return p
    return os.path.join(ROOT, 'infer_v5.exe')  # bench 基于 v5 的 --batch-test 接口

EXE = _find_engine()
MODEL = os.path.join(ROOT, "models", "Qwen2.5-14B-Instruct-Q4_K_M.gguf")
TOKENIZER_JSON = next((p for p in (os.path.join(ROOT, "tokenizer.json"),
                                   os.path.join(HERE, "tokenizer.json"))
                        if os.path.exists(p)),
                       os.path.join(ROOT, "tokenizer.json"))
GEN = 8


def load_tokenizer():
    data = json.load(open(TOKENIZER_JSON, "r", encoding="utf-8"))
    vocab = {t: i for i, t in enumerate(data["tokens"])}
    merges = [tuple(m.split()) for m in data["merges"]]
    bpe = models.BPE(vocab=vocab, merges=merges)
    tok = Tokenizer(bpe)
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens(["<|endoftext|>", "<|im_start|>", "<|im_end|>"])
    return tok


def build_chat(messages):
    p = ""
    for msg in messages:
        p += f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n"
    p += "<|im_start|>assistant\n"
    return p


def run(ids, skip_list):
    skip_arg = ["--skip", ",".join(str(l) for l in skip_list)] if skip_list else []
    proc = subprocess.Popen(
        [EXE, "--pipe", "--model", MODEL] + skip_arg,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=ROOT,
    )
    line = proc.stdout.readline()
    if line.strip() != b"OK":
        proc.terminate()
        return None, 0

    t0 = time.time()
    proc.stdin.write((" ".join(str(t) for t in ids) + "\n").encode())
    proc.stdin.write(f"{GEN}\n".encode())
    proc.stdin.flush()

    outputs = []
    for _ in range(GEN):
        line = proc.stdout.readline()
        if not line:
            break
        try:
            outputs.append(int(line.decode().strip()))
        except:
            break
    dt = time.time() - t0
    proc.terminate()
    return outputs, dt


if __name__ == "__main__":
    tokenizer = load_tokenizer()
    prompt = sys.argv[1] if len(sys.argv) > 1 else "What is the capital of France?"
    messages = [{"role": "user", "content": prompt}]
    chat = build_chat(messages)
    ids = tokenizer.encode(chat).ids

    # 14B has 48 layers
    # Test: baseline, 6-skip (12.5%), 10-skip (21%), 12-skip (25%), 14-skip (29%)
    configs = [
        ("BASELINE", []),
        ("12.5% (6L)", [19, 21, 23, 25, 27, 29]),
        ("21% (10L)", [7, 9, 11, 13, 15, 17, 19, 21, 23, 25]),
        ("25% (12L)", [7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29]),
        ("29% (14L)", [5, 7, 9, 11, 13, 15, 16, 17, 19, 21, 23, 25, 27, 29]),
    ]

    print("=" * 75)
    print("  14B MODEL PERFORMANCE BENCHMARK")
    print(f"  Model: Qwen2.5-14B-Instruct-Q4_K_M (48 layers)")
    print(f"  GPU: GTX 1650 (4GB), max_layers_gpu=9")
    print(f"  Prompt: {prompt}")
    print(f"  {len(ids)} input tokens, {GEN} gen steps")
    print("=" * 75)

    results = []
    for label, skip in configs:
        lay = 48 - len(skip)
        print(f"\n  [{label}] {lay} active layers ...", end=" ", flush=True)
        toks, dt = run(ids, skip)
        if toks:
            text = tokenizer.decode(toks)
            results.append((label, lay, dt, text))
            print(f"{dt:.0f}s ({dt/GEN:.1f}s/tok)")
            print(f"    {text[:150]}")
        else:
            print("FAILED")

    print(f"\n{'=' * 75}")
    print(f"  SUMMARY")
    print(f"{'=' * 75}")
    print(f"  {'Strategy':<16} {'Layers':>6} {'Time':>8} {'tok/s':>8} {'Rel':>8} {'Quality'}")
    base_time = results[0][2] if results else 1
    for label, lay, dt, text in results:
        speed = GEN / dt
        rel = base_time / dt
        short = text[:60].replace("\n", " ")
        print(f"  {label:<16} {lay:>6} {dt:>7.0f}s {speed:>7.2f} {rel:>7.2f}x {short}")