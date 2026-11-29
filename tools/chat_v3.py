"""Qwen2.5-7B Chat Interface - Mandelbrot Engine"""

import subprocess
import sys
import os
import json
import time
import argparse
from tokenizers import Tokenizer, models, pre_tokenizers, decoders

TEMP = os.environ.get('TEMP', '')
MODEL_EXE = os.path.join(os.path.dirname(__file__), 'infer_v4.exe')
DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                              'llm', 'qwen2.5-7b-instruct-q4_k_m.gguf')
TOKENIZER_JSON = os.path.join(os.path.dirname(__file__), 'tokenizer.json')

IM_START = 151644
IM_END = 151645
EOS = 151643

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

class ModelClient:
    def __init__(self, model_path):
        self.proc = subprocess.Popen(
            [MODEL_EXE, "--pipe", "--model", model_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        line = self.proc.stdout.readline()
        if line.strip() != b"OK":
            raise RuntimeError(f"Model failed: {line}")

    def generate(self, token_ids, steps=10):
        token_str = " ".join(str(t) for t in token_ids)
        self.proc.stdin.write(token_str.encode() + b"\n")
        self.proc.stdin.flush()
        self.proc.stdin.write(f"{steps}\n".encode())
        self.proc.stdin.flush()

        outputs = []
        for _ in range(steps):
            line = self.proc.stdout.readline()
            if not line:
                break
            try:
                token = int(line.decode().strip())
                outputs.append(token)
            except:
                break
        return outputs

    def close(self):
        self.proc.terminate()

def main():
    parser = argparse.ArgumentParser(description="Mandelbrot Chat Interface")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="GGUF model path")
    args = parser.parse_args()

    print("Loading tokenizer...", file=sys.stderr)
    tokenizer = load_tokenizer()

    print("Starting model...", file=sys.stderr)
    model = ModelClient(args.model)

    print("Ready!\n")
    messages = []
    print("Qwen2.5-7B Chat (Ctrl+C to exit)\n" + "=" * 40)

    while True:
        try:
            text = input("\nYou: ")
        except (EOFError, KeyboardInterrupt):
            break
        if not text.strip():
            continue

        messages.append({"role": "user", "content": text})
        prompt = build_chat(messages)
        prompt_ids = tokenizer.encode(prompt).ids

        steps = 50
        print(f"  ({len(prompt_ids)} prompt tokens, generating {steps}...)", file=sys.stderr, end='')
        sys.stderr.flush()

        t0 = time.time()
        out_ids = model.generate(prompt_ids, steps=steps)
        dt = time.time() - t0
        print(f" {dt:.0f}s)", file=sys.stderr)

        if out_ids:
            reply_ids = [t for t in out_ids if t not in (EOS, IM_END)]
            reply = tokenizer.decode(reply_ids)
            print(f"\nAI: {reply}")
            messages.append({"role": "assistant", "content": reply})
        else:
            print("\nAI: (no output)")

    model.close()

if __name__ == "__main__":
    main()
