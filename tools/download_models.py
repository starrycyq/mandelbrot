import os, subprocess, sys

models = [
    ("Qwen2.5-0.5B-Instruct-Q4_K_M.gguf", "bartowski/Qwen2.5-0.5B-Instruct-GGUF"),
    ("Qwen2.5-1.5B-Instruct-Q4_K_M.gguf", "bartowski/Qwen2.5-1.5B-Instruct-GGUF"),
    ("Qwen2.5-3B-Instruct-Q4_K_M.gguf", "bartowski/Qwen2.5-3B-Instruct-GGUF"),
    ("Llama-3.2-1B-Instruct-Q4_K_M.gguf", "bartowski/Llama-3.2-1B-Instruct-GGUF"),
]

target_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
os.makedirs(target_dir, exist_ok=True)

for filename, repo in models:
    dest = os.path.join(target_dir, filename)
    if os.path.exists(dest) and os.path.getsize(dest) > 100 * 1024 * 1024:
        print(f"[SKIP] {filename} ({os.path.getsize(dest)//(1024*1024)}MB)")
        continue

    url = f"https://hf-mirror.com/{repo}/resolve/main/{filename}"
    print(f"\n[DOWNLOAD] {filename}")
    print(f"  URL: {url}")

    ret = subprocess.run([
        "curl", "-L", "-o", dest, url,
        "--connect-timeout", "30",
        "--retry", "3",
        "--retry-delay", "5",
        "--progress-bar"
    ])

    if ret.returncode == 0:
        size_mb = os.path.getsize(dest) // (1024 * 1024)
        print(f"[DONE] {filename} ({size_mb}MB)")
    else:
        print(f"[FAIL] {filename}")
        sys.exit(1)

print("\nAll downloads complete.")
