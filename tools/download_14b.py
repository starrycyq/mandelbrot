import os, subprocess, sys

filename = "Qwen2.5-14B-Instruct-Q4_K_M.gguf"
repo = "bartowski/Qwen2.5-14B-Instruct-GGUF"
target_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")

os.makedirs(target_dir, exist_ok=True)
dest = os.path.join(target_dir, filename)

if os.path.exists(dest) and os.path.getsize(dest) > 5 * 1024 * 1024 * 1024:
    print(f"[SKIP] {filename} already exists ({os.path.getsize(dest)//(1024*1024)}MB)")
    sys.exit(0)

url = f"https://hf-mirror.com/{repo}/resolve/main/{filename}"
print(f"[DOWNLOAD] {filename} (~8.3GB)")
print(f"  URL: {url}")

ret = subprocess.run([
    "curl", "-L", "-o", dest, url,
    "--connect-timeout", "30",
    "--retry", "5",
    "--retry-delay", "10",
    "--progress-bar",
    "-C", "-"
])

if ret.returncode == 0:
    size_mb = os.path.getsize(dest) // (1024 * 1024)
    print(f"[DONE] {filename} ({size_mb}MB)")
else:
    print(f"[FAIL] {filename} (retry with python download_14b.py)")
    sys.exit(1)