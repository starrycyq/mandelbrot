"""Robustness test: 21% skip across multiple prompts"""
import subprocess
import sys
import os
import json
import time
from tokenizers import Tokenizer, models, pre_tokenizers, decoders

DIR = os.path.dirname(os.path.abspath(__file__))
EXE = os.path.join(DIR, "infer_v5.exe")
MODEL = os.path.join(os.path.dirname(DIR), "llm", "qwen2.5-7b-instruct-q4_k_m.gguf")
TOKENIZER_JSON = os.path.join(DIR, "tokenizer.json")

IM_START = 151644
IM_END = 151645

SKIP_LAYERS = [7, 12, 15, 16, 17, 22]
GEN_STEPS = 25

PROMPTS = [
    "Write a haiku about programming.",
    "Explain quantum computing in simple terms.",
    "What is 15 * 37?",
    "Tell me a short joke.",
]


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
    prompt = ""
    for msg in messages:
        prompt += f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n"
    prompt += "<|im_start|>assistant\n"
    return prompt


def run_chat(token_ids, skip_layers):
    skip_arg = f"--skip {','.join(str(l) for l in skip_layers)}" if skip_layers else ""
    proc = subprocess.Popen(
        [EXE, "--pipe", "--model", MODEL] + (skip_arg.split() if skip_arg else []),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        cwd=DIR,
    )
    line = proc.stdout.readline()
    if line.strip() != b"OK":
        proc.terminate()
        return None, 0

    proc.stdin.write((" ".join(str(t) for t in token_ids) + "\n").encode())
    proc.stdin.write(f"{GEN_STEPS}\n".encode())
    proc.stdin.flush()

    outputs = []
    for _ in range(GEN_STEPS):
        line = proc.stdout.readline()
        if not line:
            break
        try:
            outputs.append(int(line.decode().strip()))
        except:
            break
    proc.terminate()
    return outputs, 0


if __name__ == "__main__":
    tokenizer = load_tokenizer()

    print("=" * 70)
    print(f"  21% LAYER SKIP ROBUSTNESS TEST")
    print(f"  Skip: L{','.join(str(l) for l in SKIP_LAYERS)} ({len(SKIP_LAYERS)}/28 layers)")
    print(f"  Gen steps: {GEN_STEPS}")
    print("=" * 70)

    for prompt in PROMPTS:
        messages = [{"role": "user", "content": prompt}]
        chat_text = build_chat(messages)
        token_ids = tokenizer.encode(chat_text).ids

        print(f"\n{'─' * 70}")
        print(f"  PROMPT: {prompt}")

        t0 = time.time()
        baseline_tokens, _ = run_chat(token_ids, [])
        t_base = time.time() - t0

        t1 = time.time()
        skip_tokens, _ = run_chat(token_ids, SKIP_LAYERS)
        t_skip = time.time() - t1

        b_text = tokenizer.decode(baseline_tokens) if baseline_tokens else "(FAILED)"
        s_text = tokenizer.decode(skip_tokens) if skip_tokens else "(FAILED)"

        print(f"  BASELINE ({t_base:.0f}s): {b_text[:200]}")
        print(f"  21% SKIP ({t_skip:.0f}s): {s_text[:200]}")
        print(f"  Speedup: {t_base/t_skip:.2f}x" if t_skip > 0 else "  Speedup: N/A")