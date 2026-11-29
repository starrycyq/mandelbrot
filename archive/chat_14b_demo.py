"""14B Interactive Demo — multi-turn Chinese conversation"""
import subprocess, os, sys, json, time
from tokenizers import Tokenizer, models, pre_tokenizers, decoders

DIR = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(os.path.dirname(DIR), "llm", "Qwen2.5-14B-Instruct-Q4_K_M.gguf")
EXE = os.path.join(DIR, "infer_v5.exe")
TOKENIZER_JSON = os.path.join(DIR, "tokenizer.json")

IM_START, IM_END, EOS = 151644, 151645, 151643

def load_tokenizer():
    data = json.load(open(TOKENIZER_JSON, "r", encoding="utf-8"))
    vocab = {t: i for i, t in enumerate(data["tokens"])}
    merges = [tuple(m.split()) for m in data["merges"]]
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges))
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

def main():
    skip = sys.argv[1] if len(sys.argv) > 1 else ""
    skip_flag = ["--skip", skip] if skip else []

    print("=" * 60)
    print("  14B INTERACTIVE DEMO")
    print(f"  Model: {os.path.basename(MODEL)}")
    if skip:
        print(f"  Skip:  {skip}")
    print("=" * 60)

    sys.stdout.write("Loading tokenizer... ")
    sys.stdout.flush()
    tokenizer = load_tokenizer()
    print("OK")

    sys.stdout.write("Starting model engine... ")
    sys.stdout.flush()
    proc = subprocess.Popen(
        [EXE, "--pipe", "--model", MODEL] + skip_flag,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    while True:
        line = proc.stdout.readline()
        if not line:
            print("FAIL: engine exited early")
            return
        if line.strip() == b"OK":
            break
    print("OK\n")

    messages = []
    questions = [
        "你好！请用中文简单介绍一下你自己。",
        "请用一句话解释什么是人工智能。",
        "用中文写一首关于秋天的五言绝句。",
    ]

    for i, q in enumerate(questions):
        messages.append({"role": "user", "content": q})
        prompt = build_chat(messages)
        prompt_ids = tokenizer.encode(prompt).ids

        gen_steps = 20
        print(f"[Round {i+1}] Q: {q}")
        print(f"  ({len(prompt_ids)} prompt tokens, generating {gen_steps}...)")
        sys.stdout.flush()

        token_str = " ".join(str(t) for t in prompt_ids)
        proc.stdin.write(token_str.encode() + b"\n")
        proc.stdin.write(f"{gen_steps}\n".encode())
        proc.stdin.flush()

        t0 = time.time()
        out_ids = []
        for _ in range(gen_steps):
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

        print(f"  A: {reply}")
        print(f"  ({len(out_ids)} tokens, {dt:.0f}s, {dt/len(out_ids):.1f}s/tok)\n")
        sys.stdout.flush()

        if reply_ids:
            messages.append({"role": "assistant", "content": reply})
        else:
            messages = messages[:-1]

    proc.terminate()
    print("=" * 60)
    print("  DEMO COMPLETE")
    print("=" * 60)

if __name__ == "__main__":
    main()
