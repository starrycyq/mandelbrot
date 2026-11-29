#!/bin/bash
# build_infer.sh - 编译推理引擎
# 用法:
#   bash build_infer.sh                    # 编译 infer_v5.cu (default)
#   bash build_infer.sh v7                 # 编译 infer_v7.cu
#   bash build_infer.sh v4                 # 编译 infer_v4.cu
#   MSVC_PATH=... bash build_infer.sh      # 手动指定 MSVC 路径
#   CUDA_ARCH=sm_86 bash build_infer.sh    # 指定 GPU 架构

set -e
ENGINE_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(dirname "$ENGINE_DIR")"   # 项目根目录
cd "$ENGINE_DIR"

# ─── 选择版本 ───
VER="${1:-v5}"
if [[ "$VER" == v* ]]; then
    shift
fi
SRC="infer_${VER}.cu"
# 产物输出到项目根目录（../ = 根目录）——README 与 tools/ 脚本 (chat_v3 / bench_14b) 都在那找
OUT="../infer_${VER}.exe"

# ─── CUDA 架构选择 ───
# sm_75 = Turing  (GTX 1650/1660, RTX 2060/2070/2080)
# sm_80 = Ampere  (RTX 3060/3070/3080/3090, A100)
# sm_86 = Ampere  (RTX 3050/3060 Ti and newer)
# sm_89 = Ada     (RTX 4060/4070/4080/4090)
CUDA_ARCH="${CUDA_ARCH:-sm_75}"

# ─── MSVC 自动检测 ───
detect_msvc() {
    if [ -n "$MSVC_PATH" ]; then
        echo "  MSVC: using user-specified: $MSVC_PATH"
        return
    fi

    local vs_base="/c/Program Files/Microsoft Visual Studio/2022"
    local edition=""
    for e in Enterprise Professional Community; do
        if [ -d "$vs_base/$e" ]; then
            edition="$e"
            break
        fi
    done

    if [ -z "$edition" ]; then
        # 尝试 VS 2019
        vs_base="/c/Program Files (x86)/Microsoft Visual Studio/2019"
        for e in Enterprise Professional Community; do
            if [ -d "$vs_base/$e" ]; then
                edition="$e"
                break
            fi
        done
    fi

    if [ -z "$edition" ]; then
        echo "WARNING: Cannot find Visual Studio. Trying without MSVC..."
        echo "  If compilation fails, set MSVC_PATH manually:"
        echo '  MSVC_PATH="/c/.../bin/HostX64/x64" bash build_infer.sh'
        return
    fi

    # 找到最新的 MSVC 版本
    local msvc_dir="$vs_base/$edition/VC/Tools/MSVC"
    local latest_ver=$(ls -1 "$msvc_dir" 2>/dev/null | sort -V | tail -1)
    if [ -z "$latest_ver" ]; then
        echo "WARNING: MSVC found but no version dir. Trying without..."
        return
    fi

    MSVC_PATH="$msvc_dir/$latest_ver/bin/HostX64/x64"
    echo "  MSVC: auto-detected: $MSVC_PATH"
}

detect_msvc

if [ -n "$MSVC_PATH" ] && [ -d "$MSVC_PATH" ]; then
    export PATH="$MSVC_PATH:$PATH"
fi

# ─── 检查 nvcc ───
if ! command -v nvcc &>/dev/null; then
    echo "ERROR: nvcc not found in PATH."
    echo "  Install CUDA Toolkit from: https://developer.nvidia.com/cuda-toolkit"
    echo "  Or add nvcc to PATH, typically:"
    echo "  export PATH=\"/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.x/bin:\$PATH\""
    exit 1
fi

echo "CUDA: $(nvcc --version | grep 'release' | head -1)"
echo "ARCH: $CUDA_ARCH"
echo ""

# ─── 编译 ───
echo "Building ${SRC} ..."
nvcc -o "${OUT}" "${SRC}" \
    -arch="$CUDA_ARCH" \
    -O3 \
    -use_fast_math \
    --expt-relaxed-constexpr \
    --default-stream per-thread \
    -diag-suppress 550 \
    "$@"

if [ $? -eq 0 ]; then
    size=$(wc -c < "${OUT}" 2>/dev/null || stat -c%s "${OUT}" 2>/dev/null || echo "?")
    echo ""
    echo "SUCCESS: built ($size bytes) -> 项目根目录 ${OUT}"
    echo ""
    echo "Note: exe 生成在项目根目录（tools/ 脚本在那里找它）"
    echo "Quick test (project root):"
    echo '  echo "311 500 3" | ./infer_'"${VER}"'.exe --model path/to/model.gguf --batch-test'
else
    echo ""
    echo "FAILED. Common issues:"
    echo "  1. MSVC not found: set MSVC_PATH manually"
    echo "  2. Wrong CUDA arch: try CUDA_ARCH=sm_75 bash build_infer.sh"
    echo "  3. CUDA Toolkit not installed"
    exit 1
fi
