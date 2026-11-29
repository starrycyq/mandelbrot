"""Real conversation test for inference engine"""

import subprocess, sys, os, json, time, argparse
from tokenizers import Tokenizer, models, pre_tokenizers, decoders

DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_EXE = os.path.join(DIR, "infer_v4.exe")
TOKENIZER_JSON = os.path.join(DIR, "tokenizer.json")

IM_START, IM_END, EOS = 151644, 151645, 151643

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

def test_model(model_path, label):
    import threading
    print(f"\n{'='*60}")
    print(f"TEST: {label}")
    print(f"Model: {model_path}")
    print(f"{'='*60}")

    tokenizer = load_tokenizer()
    proc = subprocess.Popen(
        [MODEL_EXE, "--pipe", "--model", model_path],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )

    def drain_stderr():
        pass

    line = proc.stdout.readline()
    if line.strip() != b"OK":
        print(f"  FAIL: Model init error: {line}")
        proc.kill()
        return
    print(f"  Init OK")

    test_questions = [
        "What is 2+2? Answer briefly.",
        "Say hello and introduce yourself in one sentence.",
    ]

    messages = []
    for i, question in enumerate(test_questions):
        messages.append({"role": "user", "content": question})
        prompt = build_chat(messages)
        prompt_ids = tokenizer.encode(prompt).ids
        print(f"  Prompt tokens: {len(prompt_ids)}")

        steps = 25
        token_str = " ".join(str(t) for t in prompt_ids)
        proc.stdin.write(token_str.encode() + b"\n")
        proc.stdin.write(f"{steps}\n".encode())
        proc.stdin.flush()

        t0 = time.time()
        out_ids = []
        for _ in range(steps):
            line = proc.stdout.readline()
            if not line:
                break
            try:
                tid = int(line.decode().strip())
                out_ids.append(tid)
                if tid == EOS or tid == IM_END:
                    break
            except:
                break
        dt = time.time() - t0

        reply_ids = [t for t in out_ids if t not in (EOS, IM_END)]
        reply = tokenizer.decode(reply_ids)

        print(f"\n  [{i+1}] Q: {question}")
        print(f"  [{i+1}] Raw tokens: {out_ids[:15]}{'...' if len(out_ids)>15 else ''}")
        print(f"  [{i+1}] A: {reply[:300]}")
        print(f"  [{i+1}]   ({len(out_ids)} tok, {dt:.1f}s)")

        if reply_ids:
            messages.append({"role": "assistant", "content": reply})
        else:
            messages = messages[:-1]
            print(f"  [{i+1}] WARNING: empty output, skipping this turn")

    proc.terminate()
    proc.wait(timeout=5)
    time.sleep(1)
    print(f"\n  {label}: DONE")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="Single model to test")
    parser.add_argument("--all", action="store_true", help="Test all models")
    args = parser.parse_args()

    models = {}

    if args.model:
        name = os.path.basename(args.model)
        models[name] = args.model
    elif args.all:
        llm = os.path.join(os.path.dirname(DIR), "llm")
        for f in sorted(os.listdir(llm)):
            if f.endswith(".gguf"):
                models[f] = os.path.join(llm, f)
    else:
        llm = os.path.join(os.path.dirname(DIR), "llm")
        default = os.path.join(llm, "qwen2.5-7b-instruct-q4_k_m.gguf")
        models["qwen2.5-7b"] = default

    for label, path in models.items():
        if not os.path.exists(path):
            print(f"SKIP {label}: not found at {path}")
            continue
        test_model(path, label)

if __name__ == "__main__":
    main()
