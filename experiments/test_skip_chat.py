"""Quick chat quality test for different layer skip strategies"""
import subprocess, time, sys, os

DIR = os.path.dirname(os.path.abspath(__file__))
EXE = os.path.join(DIR, "infer_v5.exe")
MODEL = os.path.join(os.path.dirname(DIR), "llm", "qwen2.5-7b-instruct-q4_k_m.gguf")


def test_chat(skip_layers, label, prompt="Hello! Who are you?"):
    skip_arg = f"--skip {','.join(str(l) for l in skip_layers)}" if skip_layers else ""
    cmd = f'echo "{prompt}" | "{EXE}" --model "{MODEL}" --pipe {skip_arg}'

    print(f"\n{'=' * 60}")
    print(f"  {label}")
    print(f"  Skip layers: {skip_layers if skip_layers else '(none)'}")
    print(f"  Prompt: {prompt}")
    print(f"{'=' * 60}")

    t0 = time.time()
    try:
        proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=600, cwd=DIR)
    except subprocess.TimeoutExpired:
        print("  TIMEOUT after 600s")
        return

    dt = time.time() - t0

    stdout = proc.stdout.strip()
    stderr = proc.stderr.strip()

    if stderr:
        print(f"  [STDERR] {stderr[:300]}")

    lines = stdout.split('\n')
    gen_lines = [l.strip() for l in lines if l.strip() and not l.startswith('[DIAG]') and l != 'OK']

    if gen_lines:
        text = ' '.join(gen_lines)
        print(f"  [Time] {dt:.0f}s")
        print(f"  [Output] {text[:600]}")
    else:
        print(f"  [Time] {dt:.0f}s")
        print(f"  [Output] (empty)")
        if stdout:
            print(f"  [Raw stdout] {stdout[:300]}")


if __name__ == "__main__":
    prompt = sys.argv[1] if len(sys.argv) > 1 else "Hello! Who are you?"

    test_chat([], "BASELINE (no skip)")
    test_chat([7, 12, 15, 16, 17, 22], "21% SKIP (6 layers)", prompt)
    test_chat([7, 9, 12, 15, 16, 17, 22, 23], "29% SKIP (8 layers)", prompt)