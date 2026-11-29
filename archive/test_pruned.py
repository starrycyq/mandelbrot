"""Verify pruned model chat quality"""
import subprocess
import os
import json
import time
from tokenizers import Tokenizer, models, pre_tokenizers, decoders

DIR = os.path.dirname(os.path.abspath(__file__))
EXE = os.path.join(DIR, "infer_v5.exe")
ORIG = os.path.join(os.path.dirname(DIR), "llm", "qwen2.5-7b-instruct-q4_k_m.gguf")
PRUNED = os.path.join(os.path.dirname(DIR), "llm", "qwen2.5-7b-instruct-q4_k_m-pruned21.gguf")
TOKENIZER_JSON = os.path.join(DIR, "tokenizer.json")

GEN = 25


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


def run(model_path, token_ids):
    proc = subprocess.Popen(
        [EXE, "--pipe", "--model", model_path],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=DIR,
    )
    line = proc.stdout.readline()
    if line.strip() != b"OK":
        proc.terminate()
        return None, 0
    proc.stdin.write((" ".join(str(t) for t in token_ids) + "\n").encode())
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
    proc.terminate()
    return outputs


if __name__ == "__main__":
    tokenizer = load_tokenizer()

    prompts = [
        "What is the capital of France?",
        "Explain quantum computing in simple terms.",
    ]

    print("=" * 70)
    print("  PRUNED MODEL VERIFICATION (21% layers removed)")
    print(f"  Original: {os.path.getsize(ORIG)>>20} MB")
    print(f"  Pruned:   {os.path.getsize(PRUNED)>>20} MB")
    print("=" * 70)

    for prompt in prompts:
        messages = [{"role": "user", "content": prompt}]
        chat = build_chat(messages)
        ids = tokenizer.encode(chat).ids

        print(f"\n{'─' * 70}")
        print(f"  PROMPT: {prompt}")

        t0 = time.time()
        orig_toks = run(ORIG, ids)
        t_orig = time.time() - t0

        t1 = time.time()
        pruned_toks = run(PRUNED, ids)
        t_pruned = time.time() - t1

        print(f"  ORIGINAL ({t_orig:.0f}s): {tokenizer.decode(orig_toks)[:200]}")
        print(f"  PRUNED   ({t_pruned:.0f}s): {tokenizer.decode(pruned_toks)[:200]}")
        print(f"  Speedup: {t_orig/t_pruned:.2f}x" if t_pruned > 0 else "  Speedup: N/A")