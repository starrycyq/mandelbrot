"""Quality test: compare chat output across different layer skip strategies using pipe mode"""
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


def test_chat_pipe(skip_layers, label, prompt="Hello! Who are you?", gen_steps=25):
    tokenizer = load_tokenizer()
    messages = [{"role": "user", "content": prompt}]
    chat_text = build_chat(messages)
    token_ids = tokenizer.encode(chat_text).ids

    skip_arg = f"--skip {','.join(str(l) for l in skip_layers)}" if skip_layers else ""

    print(f"\n{'=' * 60}")
    print(f"  {label}")
    print(f"  Skip: {skip_layers if skip_layers else '(none)'} ({len(skip_layers)}/{28})")
    print(f"  Prompt: {prompt}")
    print(f"  Input tokens: {len(token_ids)} | Gen steps: {gen_steps}")
    print(f"{'=' * 60}")

    t0 = time.time()

    proc = subprocess.Popen(
        [EXE, "--pipe", "--model", MODEL] + (skip_arg.split() if skip_arg else []),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=DIR,
    )

    line = proc.stdout.readline()
    if line.strip() != b"OK":
        print(f"  FAILED to init: {line}")
        proc.terminate()
        return None

    token_str = " ".join(str(t) for t in token_ids)
    proc.stdin.write(token_str.encode() + b"\n")
    proc.stdin.write(f"{gen_steps}\n".encode())
    proc.stdin.flush()

    outputs = []
    for _ in range(gen_steps):
        line = proc.stdout.readline()
        if not line:
            break
        try:
            token = int(line.decode().strip())
            outputs.append(token)
        except:
            break

    proc.terminate()
    dt = time.time() - t0

    if outputs:
        text = tokenizer.decode(outputs)
        print(f"  [Time] {dt:.0f}s ({dt/gen_steps:.1f}s/tok)")
        print(f"  [Tokens] {outputs}")
        print(f"  [Text] {text[:300]}")
        return text
    else:
        print(f"  [Time] {dt:.0f}s")
        print(f"  [Output] (empty)")
        stderr = proc.stderr.read().decode()
        if stderr:
            print(f"  [STDERR] {stderr[:200]}")
        return None


if __name__ == "__main__":
    prompt = sys.argv[1] if len(sys.argv) > 1 else "What is the capital of France?"

    baseline = test_chat_pipe([], "BASELINE", prompt)
    skip6 = test_chat_pipe([7, 12, 15, 16, 17, 22], "21% SKIP", prompt)
    skip8 = test_chat_pipe([7, 9, 12, 15, 16, 17, 22, 23], "29% SKIP", prompt)

    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    print(f"  BASELINE: {baseline[:200] if baseline else 'FAILED'}")
    print(f"  21% SKIP: {skip6[:200] if skip6 else 'FAILED'}")
    print(f"  29% SKIP: {skip8[:200] if skip8 else 'FAILED'}")