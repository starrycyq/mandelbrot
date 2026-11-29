// infer_v6.cu - CUDA Graphs + Kernel Fusion inference engine v6
// Key optimizations:
// 1. CUDA Graphs: pre-recorded kernel graphs eliminate per-kernel launch
// overhead
// 2. Double-Graph Architecture: 2 graphs per layer × 2 buffers = 4 graphs/layer
// 3. Kernel Fusion: Q+K GEMV + RoPE fused into single kernel
// 4. Norm Weight Preloading: all normalization weights loaded to GPU at init
// 5. All-Layer Preloading: preload all layers when VRAM permits
// 6. Layer Skip: verified redundant layer skipping from v5
// 7. Batch Prefill + Double-Buffer from v5
#define _CRT_SECURE_NO_WARNINGS
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <random>
#include <string>
#include <unordered_map>
#include <windows.h>

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t e = call;                                                      \
    if (e) {                                                                   \
      printf("CUDA ERR %s:%d %s\n", __FILE__, __LINE__,                        \
             cudaGetErrorString(e));                                           \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

int g_NE = 3584, g_NH = 28, g_NK = 4, g_HD = 128, g_FF = 18944, g_VOC = 151936,
    g_MS = 1024;
float g_THETA = 1000000.0f;
bool g_pipe = false;
int g_skip_layers[32];
int g_nskip = 0;
__device__ int g_dev_pos;
bool is_skip(int l) {
  for (int i = 0; i < g_nskip; i++)
    if (g_skip_layers[i] == l)
      return true;
  return false;
}
bool g_batch_test = false;
bool g_debug = false;
int g_num_layers = 28;
const char *g_model_path = 0;

struct Tensor {
  uint64_t off;
  uint32_t type;
  uint64_t ne[2];
};
std::unordered_map<std::string, Tensor> tensors;

char *gs(char *&p) {
  uint64_t l = *(uint64_t *)p;
  p += 8;
  char *s = new char[l + 1];
  memcpy(s, p, l);
  s[l] = 0;
  p += l;
  return s;
}

size_t tensor_gpu_size(const Tensor &t) {
  size_t sz = t.ne[0] * t.ne[1];
  switch (t.type) {
  case 0:
    sz *= 4;
    break;
  case 12:
    sz = (sz + 255) / 256 * 144;
    break;
  case 14:
    sz = (sz + 255) / 256 * 210;
    break;
  case 6:
    sz = (sz + 31) / 32 * 22;
    break;
  case 8:
    sz = (sz + 31) / 32 * 34;
    break;
  default:
    sz *= 4;
    break;
  }
  return sz;
}

// === GPU KERNELS ===

__global__ void rmsnorm_k(float *o, const float *x, const float *w, int n,
                          float eps) {
  int t = threadIdx.x, items = (n + blockDim.x - 1) / blockDim.x;
  int start = t * items, end = min(start + items, n);
  float ls = 0;
  for (int i = start; i < end; i++)
    ls += x[i] * x[i];
  for (int off = 16; off > 0; off >>= 1)
    ls += __shfl_xor_sync(0xFFFFFFFF, ls, off);
  __shared__ float s[32];
  if ((t & 31) == 0)
    s[t >> 5] = ls;
  __syncthreads();
  int nw = (blockDim.x + 31) / 32;
  float v = (t < nw) ? s[t] : 0.0f;
  for (int off = 16; off > 0; off >>= 1)
    v += __shfl_xor_sync(0xFFFFFFFF, v, off);
  if (t == 0)
    s[0] = rsqrtf(v / n + eps);
  __syncthreads();
  float r = s[0];
  for (int i = start; i < end; i++)
    o[i] = x[i] * r * w[i];
}

__global__ void gemv_q4k_k(const float *__restrict__ x,
                           const uint8_t *__restrict__ W, float *__restrict__ y,
                           int N, int K, int batch, int out_stride,
                           int input_stride) {
  extern __shared__ float s_in[];
  int tid = threadIdx.x, row = blockIdx.x * blockDim.x + tid;
  int b_idx = blockIdx.y, nb = (K + 255) / 256;
  float acc = 0;
  const float *xb = x + (size_t)b_idx * input_stride;
  float *yb = y + (size_t)b_idx * out_stride;

  for (int b = 0; b < nb; b++) {
    int base = b * 256;
    for (int i = tid; i < 256; i += blockDim.x) {
      int idx = base + i;
      s_in[i] = (idx < K) ? xb[idx] : 0.0f;
    }
    __syncthreads();
    if (row < N) {
      const uint8_t *blk = W + ((size_t)row * nb + b) * 144;
      float d = __half2float(*(const half *)blk);
      float dmin = __half2float(*(const half *)(blk + 2));
      const uint8_t *sc = blk + 4, *qs = blk + 16;
      int scales[8], mins[8];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        scales[i] = sc[i] & 0x3F;
        mins[i] = sc[i + 4] & 0x3F;
      }
#pragma unroll
      for (int i = 4; i < 8; i++) {
        scales[i] = (sc[i + 4] & 0xF) | ((sc[i - 4] >> 6) << 4);
        mins[i] = (sc[i + 4] >> 4) | ((sc[i] >> 6) << 4);
      }
#pragma unroll
      for (int g = 0; g < 4; g++) {
        float d1 = d * (float)scales[2 * g], m1 = dmin * (float)mins[2 * g];
        float d2 = d * (float)scales[2 * g + 1],
              m2 = dmin * (float)mins[2 * g + 1];
#pragma unroll
        for (int l = 0; l < 32; l++) {
          int qb = qs[g * 32 + l];
          acc = fmaf(fmaf(d1, (float)(qb & 0xF), -m1), s_in[g * 64 + l], acc);
          acc =
              fmaf(fmaf(d2, (float)(qb >> 4), -m2), s_in[g * 64 + 32 + l], acc);
        }
      }
    }
    __syncthreads();
  }
  if (row < N)
    yb[row] = acc;
}

__global__ void gemv_q6k_k(const float *__restrict__ x,
                           const uint8_t *__restrict__ W, float *__restrict__ y,
                           int N, int K, int batch, int out_stride,
                           int input_stride) {
  extern __shared__ float s_in[];
  int tid = threadIdx.x, row = blockIdx.x * blockDim.x + tid;
  int b_idx = blockIdx.y, nb = (K + 255) / 256;
  float acc = 0;
  const float *xb = x + (size_t)b_idx * input_stride;
  float *yb = y + (size_t)b_idx * out_stride;

  for (int b = 0; b < nb; b++) {
    int base = b * 256;
    for (int i = tid; i < 256; i += blockDim.x) {
      int idx = base + i;
      s_in[i] = (idx < K) ? xb[idx] : 0.0f;
    }
    __syncthreads();
    if (row < N) {
      const uint8_t *blk = W + ((size_t)row * nb + b) * 210;
      float d = __half2float(*(const half *)(blk + 208));
      const uint8_t *ql = blk, *qh = blk + 128;
      const int8_t *sc = (const int8_t *)(blk + 192);
      for (int nsg = 0; nsg < 2; nsg++) {
        int voff = nsg * 128;
        const uint8_t *ql_sg = ql + nsg * 64, *qh_sg = qh + nsg * 32;
#pragma unroll
        for (int l = 0; l < 32; l++) {
          int is = l / 16;
          int q1 = (int)((ql_sg[l] & 0xF) | ((qh_sg[l] & 0x3) << 4)) - 32;
          int q2 =
              (int)((ql_sg[l + 32] & 0xF) | (((qh_sg[l] >> 2) & 0x3) << 4)) -
              32;
          int q3 = (int)((ql_sg[l] >> 4) | (((qh_sg[l] >> 4) & 0x3) << 4)) - 32;
          int q4 =
              (int)((ql_sg[l + 32] >> 4) | (((qh_sg[l] >> 6) & 0x3) << 4)) - 32;
          float s1 = (float)sc[nsg * 8 + is + 0],
                s2 = (float)sc[nsg * 8 + is + 2];
          float s3 = (float)sc[nsg * 8 + is + 4],
                s4 = (float)sc[nsg * 8 + is + 6];
          acc = fmaf(d * s1 * (float)q1, s_in[voff + l], acc);
          acc = fmaf(d * s2 * (float)q2, s_in[voff + 32 + l], acc);
          acc = fmaf(d * s3 * (float)q3, s_in[voff + 64 + l], acc);
          acc = fmaf(d * s4 * (float)q4, s_in[voff + 96 + l], acc);
        }
      }
    }
    __syncthreads();
  }
  if (row < N)
    yb[row] = acc;
}

__global__ void gemv_q5k_k(const float *__restrict__ x,
                           const uint8_t *__restrict__ W, float *__restrict__ y,
                           int N, int K, int batch, int out_stride,
                           int input_stride) {
  extern __shared__ float s_in[];
  int tid = threadIdx.x, row = blockIdx.x * blockDim.x + tid;
  int b_idx = blockIdx.y, nb = (K + 31) / 32;
  float acc = 0;
  const float *xb = x + (size_t)b_idx * input_stride;
  float *yb = y + (size_t)b_idx * out_stride;

  for (int b = 0; b < nb; b++) {
    int base = b * 32;
    for (int i = tid; i < 32; i += blockDim.x) {
      int idx = base + i;
      s_in[i] = (idx < K) ? xb[idx] : 0.0f; // Q5K yb fix
    }
    __syncthreads();
    if (row < N) {
      const uint8_t *blk = W + ((size_t)row * nb + b) * 22;
      float d = __half2float(*(const half *)blk);
      uint32_t qh;
      memcpy(&qh, blk + 2, 4);
      const uint8_t *qs = blk + 6;
#pragma unroll
      for (int j = 0; j < 16; j++) {
        int xh0 = ((qh >> j) << 4) & 0x10, xh1 = ((qh >> (j + 12))) & 0x10;
        acc = fmaf(d * (float)(((qs[j] & 0xF) | xh0) - 16), s_in[j], acc);
        acc = fmaf(d * (float)(((qs[j] >> 4) | xh1) - 16), s_in[16 + j], acc);
      }
    }
    __syncthreads();
  }
  if (row < N)
    yb[row] = acc;
}

__global__ void gemv_q8k_k(const float *__restrict__ x,
                           const uint8_t *__restrict__ W, float *__restrict__ y,
                           int N, int K, int batch, int out_stride,
                           int input_stride) {
  extern __shared__ float s_in[];
  int tid = threadIdx.x, row = blockIdx.x * blockDim.x + tid;
  int b_idx = blockIdx.y, nb = (K + 31) / 32;
  float acc = 0;
  const float *xb = x + (size_t)b_idx * input_stride;
  float *yb = y + (size_t)b_idx * out_stride;

  for (int b = 0; b < nb; b++) {
    int base = b * 32;
    for (int i = tid; i < 32; i += blockDim.x) {
      int idx = base + i;
      s_in[i] = (idx < K) ? xb[idx] : 0.0f;
    }
    __syncthreads();
    if (row < N) {
      const uint8_t *blk = W + ((size_t)row * nb + b) * 34;
      float d = __half2float(*(const half *)blk);
      const int8_t *qs = (const int8_t *)(blk + 2);
#pragma unroll
      for (int j = 0; j < 32; j++)
        acc = fmaf(d * (float)qs[j], s_in[j], acc);
    }
    __syncthreads();
  }
  if (row < N)
    yb[row] = acc;
}

__global__ void gemv_k_batch(const float *x, const float *W, float *y, int N,
                             int K, int batch, int out_stride,
                             int input_stride) {
  int j = blockIdx.x * blockDim.x + threadIdx.x, b_idx = blockIdx.y;
  if (j >= N)
    return;
  const float *xb = x + (size_t)b_idx * input_stride;
  float s = 0;
  for (int i = 0; i < K; i++)
    s += xb[i] * W[(size_t)j * K + i];
  y[(size_t)b_idx * out_stride + j] = s;
}

// === dp4a kernels ===

#define DP4A_MANUAL(a, b)                                                      \
  ((int)(uint8_t)((a) & 0xFF)) * ((int)(uint8_t)((b) & 0xFF)) +                \
      ((int)(uint8_t)(((a) >> 8) & 0xFF)) *                                    \
          ((int)(uint8_t)(((b) >> 8) & 0xFF)) +                                \
      ((int)(uint8_t)(((a) >> 16) & 0xFF)) *                                   \
          ((int)(uint8_t)(((b) >> 16) & 0xFF)) +                               \
      ((int)(uint8_t)(((a) >> 24) & 0xFF)) *                                   \
          ((int)(uint8_t)(((b) >> 24) & 0xFF))

__global__ void quantize_q8_k_batch(const float *__restrict__ x,
                                    uint8_t *__restrict__ y, int K, int batch,
                                    int q8_stride, int input_stride) {
  int blk = blockIdx.x, tid = threadIdx.x, b_idx = blockIdx.y;
  int idx = blk * 32 + tid;
  const float *xb = x + (size_t)b_idx * input_stride;
  uint8_t *yb = y + (size_t)b_idx * q8_stride;
  float v = (idx < K) ? xb[idx] : 0.0f, av = fabsf(v);
  for (int o = 16; o > 0; o >>= 1)
    av = fmaxf(av, __shfl_xor_sync(0xffffffff, av, o));
  float d = av / 127.0f;
  if (d < 1e-30f)
    d = 1.0f;
  if (tid == 0)
    *(half *)(yb + (size_t)blk * 34) = __float2half(d);
  yb[(size_t)blk * 34 + 2 + tid] =
      (uint8_t)((int8_t)((idx < K) ? roundf(v / d) : 0.0f));
}

__global__ void gemv_q4k_dp4a_fused_batch(const float *__restrict__ x,
                                          const uint8_t *__restrict__ W,
                                          float *__restrict__ y, int N, int K,
                                          int batch, int input_stride,
                                          int out_stride) {
  extern __shared__ char smem[];
  float *s_in = (float *)smem;
  int8_t *s_q8 = (int8_t *)(smem + 256 * sizeof(float));
  float *s_scales = (float *)(smem + 256 * sizeof(float) + 256);
  int tid = threadIdx.x, row = blockIdx.x * blockDim.x + tid;
  int b_idx = blockIdx.y, nb = (K + 255) / 256;
  float acc = 0.0f;
  const float *xb = x + (size_t)b_idx * input_stride;
  float *yb = y + (size_t)b_idx * out_stride;

  for (int b = 0; b < nb; b++) {
    int base = b * 256;
    for (int i = tid; i < 256; i += blockDim.x) {
      int idx = base + i;
      s_in[i] = (idx < K) ? xb[idx] : 0.0f;
    }

    int sub = tid / 32, lane = tid & 31;
    float v = s_in[sub * 32 + lane], av = fabsf(v);
    for (int o = 16; o > 0; o >>= 1)
      av = fmaxf(av, __shfl_xor_sync(0xFFFFFFFF, av, o));
    float d = av / 127.0f;
    if (d < 1e-30f)
      d = 1.0f;
    s_q8[sub * 32 + lane] = (int8_t)roundf(v / d);
    if (lane == 0)
      s_scales[sub] = d;

    __syncthreads();

    if (row < N) {
      const uint8_t *blk = W + ((size_t)row * nb + b) * 144;
      float d_w = __half2float(*(const half *)blk);
      float dm = __half2float(*(const half *)(blk + 2));
      const uint8_t *sc = blk + 4, *qs = blk + 16;
      int scales[8], mins[8];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        scales[i] = sc[i] & 0x3F;
        mins[i] = sc[i + 4] & 0x3F;
      }
#pragma unroll
      for (int i = 4; i < 8; i++) {
        scales[i] = (sc[i + 4] & 0xF) | ((sc[i - 4] >> 6) << 4);
        mins[i] = (sc[i + 4] >> 4) | ((sc[i] >> 6) << 4);
      }
#pragma unroll
      for (int g = 0; g < 4; g++) {
        float dq0 = s_scales[2 * g], dq1 = s_scales[2 * g + 1];
        float f0 = d_w * dq0, f1 = d_w * dq1;
        int se = scales[2 * g], me = mins[2 * g], so = scales[2 * g + 1],
            mo = mins[2 * g + 1];
        int s_e = 0, s_o = 0, x_e = 0, x_o = 0;
#pragma unroll
        for (int l = 0; l < 32; l += 4) {
          int qb = *(const int *)(qs + (size_t)g * 32 + l);
          int qev = (qb & 0xF) | (((qb >> 8) & 0xF) << 8) |
                    (((qb >> 16) & 0xF) << 16) | (((qb >> 24) & 0xF) << 24);
          int qod = ((qb >> 4) & 0xF) | (((qb >> 12) & 0xF) << 8) |
                    (((qb >> 20) & 0xF) << 16) | (((qb >> 28) & 0xF) << 24);
          int xev =
              ((int)(uint8_t)(int8_t)s_q8[(size_t)g * 64 + l]) |
              (((int)(uint8_t)(int8_t)s_q8[(size_t)g * 64 + l + 1]) << 8) |
              (((int)(uint8_t)(int8_t)s_q8[(size_t)g * 64 + l + 2]) << 16) |
              (((int)(uint8_t)(int8_t)s_q8[(size_t)g * 64 + l + 3]) << 24);
          int xod =
              ((int)(uint8_t)(int8_t)s_q8[(size_t)g * 64 + 32 + l]) |
              (((int)(uint8_t)(int8_t)s_q8[(size_t)g * 64 + 32 + l + 1]) << 8) |
              (((int)(uint8_t)(int8_t)s_q8[(size_t)g * 64 + 32 + l + 2])
               << 16) |
              (((int)(uint8_t)(int8_t)s_q8[(size_t)g * 64 + 32 + l + 3]) << 24);
          int xse = (int)(int8_t)s_q8[(size_t)g * 64 + l] +
                    (int)(int8_t)s_q8[(size_t)g * 64 + l + 1] +
                    (int)(int8_t)s_q8[(size_t)g * 64 + l + 2] +
                    (int)(int8_t)s_q8[(size_t)g * 64 + l + 3];
          int xso = (int)(int8_t)s_q8[(size_t)g * 64 + 32 + l] +
                    (int)(int8_t)s_q8[(size_t)g * 64 + 32 + l + 1] +
                    (int)(int8_t)s_q8[(size_t)g * 64 + 32 + l + 2] +
                    (int)(int8_t)s_q8[(size_t)g * 64 + 32 + l + 3];
          int xev_xor = xev ^ 0x80808080, xod_xor = xod ^ 0x80808080;
          int sum_qev = (qev & 0xFF) + ((qev >> 8) & 0xFF) +
                        ((qev >> 16) & 0xFF) + ((qev >> 24) & 0xFF);
          int sum_qod = (qod & 0xFF) + ((qod >> 8) & 0xFF) +
                        ((qod >> 16) & 0xFF) + ((qod >> 24) & 0xFF);
          s_e += DP4A_MANUAL(qev, xev_xor) - 128 * sum_qev;
          s_o += DP4A_MANUAL(qod, xod_xor) - 128 * sum_qod;
          x_e += xse;
          x_o += xso;
        }
        acc += f0 * se * s_e - dq0 * dm * me * x_e + f1 * so * s_o -
               dq1 * dm * mo * x_o;
      }
    }
    __syncthreads();
  }
  if (row < N)
    yb[row] = acc;
}

__global__ void gemv_q6k_dp4a_fused_batch(const float *__restrict__ x,
                                          const uint8_t *__restrict__ W,
                                          float *__restrict__ y, int N, int K,
                                          int batch, int input_stride,
                                          int out_stride) {
  extern __shared__ char smem[];
  float *s_in = (float *)smem;
  int8_t *s_q8 = (int8_t *)(smem + 256 * sizeof(float));
  float *s_scales = (float *)(smem + 256 * sizeof(float) + 256);
  int tid = threadIdx.x, row = blockIdx.x * blockDim.x + tid;
  int b_idx = blockIdx.y, nb = (K + 255) / 256;
  float acc = 0.0f;
  const float *xb = x + (size_t)b_idx * input_stride;
  float *yb = y + (size_t)b_idx * out_stride;

  for (int b = 0; b < nb; b++) {
    int base = b * 256;
    for (int i = tid; i < 256; i += blockDim.x) {
      int idx = base + i;
      s_in[i] = (idx < K) ? xb[idx] : 0.0f;
    }

    int sub = tid / 32, lane = tid & 31;
    float v = s_in[sub * 32 + lane], av = fabsf(v);
    for (int o = 16; o > 0; o >>= 1)
      av = fmaxf(av, __shfl_xor_sync(0xFFFFFFFF, av, o));
    float d = av / 127.0f;
    if (d < 1e-30f)
      d = 1.0f;
    s_q8[sub * 32 + lane] = (int8_t)roundf(v / d);
    if (lane == 0)
      s_scales[sub] = d;

    __syncthreads();

    if (row < N) {
      const uint8_t *blk = W + ((size_t)row * nb + b) * 210;
      float d_w = __half2float(*(const half *)(blk + 208));
      const uint8_t *ql = blk, *qh = blk + 128;
      const int8_t *scales = (const int8_t *)(blk + 192);
      for (int nsg = 0; nsg < 2; nsg++) {
        int voff = nsg * 128;
        const uint8_t *ql_sg = ql + (size_t)nsg * 64,
                      *qh_sg = qh + (size_t)nsg * 32;
        size_t q8_base = (size_t)b * 8 + (size_t)nsg * 4;
        float dq0 = s_scales[q8_base], dq1 = s_scales[q8_base + 1],
              dq2 = s_scales[q8_base + 2], dq3 = s_scales[q8_base + 3];
        int dp[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}},
            sumq[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}},
            sumx[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
#pragma unroll
        for (int l = 0; l < 32; l += 4) {
          int is = l / 16;
          int q_lo0 = ((int)ql_sg[l] | ((int)ql_sg[l + 1] << 8) |
                       ((int)ql_sg[l + 2] << 16) | ((int)ql_sg[l + 3] << 24));
          int q_lo1 =
              ((int)ql_sg[32 + l] | ((int)ql_sg[32 + l + 1] << 8) |
               ((int)ql_sg[32 + l + 2] << 16) | ((int)ql_sg[32 + l + 3] << 24));
          int qh_int = ((int)qh_sg[l] | ((int)qh_sg[l + 1] << 8) |
                        ((int)qh_sg[l + 2] << 16) | ((int)qh_sg[l + 3] << 24));
          int sg_qpk[4];
          sg_qpk[0] =
              ((q_lo0 & 0xF) | ((qh_int & 0x3) << 4)) |
              (((q_lo0 >> 8) & 0xF) | (((qh_int >> 8) & 0x3) << 4)) << 8 |
              (((q_lo0 >> 16) & 0xF) | (((qh_int >> 16) & 0x3) << 4)) << 16 |
              (((q_lo0 >> 24) & 0xF) | (((qh_int >> 24) & 0x3) << 4)) << 24;
          sg_qpk[1] =
              ((q_lo1 & 0xF) | (((qh_int >> 2) & 0x3) << 4)) |
              (((q_lo1 >> 8) & 0xF) | (((qh_int >> 10) & 0x3) << 4)) << 8 |
              (((q_lo1 >> 16) & 0xF) | (((qh_int >> 18) & 0x3) << 4)) << 16 |
              (((q_lo1 >> 24) & 0xF) | (((qh_int >> 26) & 0x3) << 4)) << 24;
          sg_qpk[2] =
              (((q_lo0 >> 4) & 0xF) | (((qh_int >> 4) & 0x3) << 4)) |
              (((q_lo0 >> 12) & 0xF) | (((qh_int >> 12) & 0x3) << 4)) << 8 |
              (((q_lo0 >> 20) & 0xF) | (((qh_int >> 20) & 0x3) << 4)) << 16 |
              (((q_lo0 >> 28) & 0xF) | (((qh_int >> 28) & 0x3) << 4)) << 24;
          sg_qpk[3] =
              (((q_lo1 >> 4) & 0xF) | (((qh_int >> 6) & 0x3) << 4)) |
              (((q_lo1 >> 12) & 0xF) | (((qh_int >> 14) & 0x3) << 4)) << 8 |
              (((q_lo1 >> 20) & 0xF) | (((qh_int >> 22) & 0x3) << 4)) << 16 |
              (((q_lo1 >> 28) & 0xF) | (((qh_int >> 30) & 0x3) << 4)) << 24;
          int x_off[4] = {voff + l, voff + 32 + l, voff + 64 + l,
                          voff + 96 + l};
#pragma unroll
          for (int sg = 0; sg < 4; sg++) {
            int xpk = ((int)(uint8_t)(int8_t)s_q8[x_off[sg]]) |
                      (((int)(uint8_t)(int8_t)s_q8[x_off[sg] + 1]) << 8) |
                      (((int)(uint8_t)(int8_t)s_q8[x_off[sg] + 2]) << 16) |
                      (((int)(uint8_t)(int8_t)s_q8[x_off[sg] + 3]) << 24);
            int xpk_xor = xpk ^ 0x80808080;
            int sq = (sg_qpk[sg] & 0xFF) + ((sg_qpk[sg] >> 8) & 0xFF) +
                     ((sg_qpk[sg] >> 16) & 0xFF) + ((sg_qpk[sg] >> 24) & 0xFF);
            int sx = (int)(int8_t)(xpk & 0xFF) +
                     (int)(int8_t)((xpk >> 8) & 0xFF) +
                     (int)(int8_t)((xpk >> 16) & 0xFF) +
                     (int)(int8_t)((xpk >> 24) & 0xFF);
            dp[is][sg] += DP4A_MANUAL(sg_qpk[sg], xpk_xor);
            sumq[is][sg] += sq;
            sumx[is][sg] += sx;
          }
        }
        float dq_sg[4] = {dq0, dq1, dq2, dq3};
#pragma unroll
        for (int is = 0; is < 2; is++) {
          float s0 = (float)scales[nsg * 8 + is + 0],
                s1 = (float)scales[nsg * 8 + is + 2],
                s2 = (float)scales[nsg * 8 + is + 4],
                s3 = (float)scales[nsg * 8 + is + 6];
          float ss[4] = {s0, s1, s2, s3};
#pragma unroll
          for (int sg = 0; sg < 4; sg++)
            acc = fmaf(
                d_w * ss[sg] * dq_sg[sg],
                (float)(dp[is][sg] - 128 * sumq[is][sg] - 32 * sumx[is][sg]),
                acc);
        }
      }
    }
    __syncthreads();
  }
  if (row < N)
    yb[row] = acc;
}

__global__ void gemv_q5k_dp4a_fused_batch(const float *__restrict__ x,
                                          const uint8_t *__restrict__ W,
                                          float *__restrict__ y, int N, int K,
                                          int batch, int input_stride,
                                          int out_stride) {
  extern __shared__ char smem[];
  int8_t *s_q8 = (int8_t *)smem;
  float *s_scale = (float *)(smem + 32);
  int tid = threadIdx.x, row = blockIdx.x * blockDim.x + tid;
  int b_idx = blockIdx.y, nb = (K + 31) / 32;
  float acc = 0.0f;
  const float *xb = x + (size_t)b_idx * input_stride;
  float *yb = y + (size_t)b_idx * out_stride;

  for (int b = 0; b < nb; b++) {
    int base = b * 32, idx = base + tid;
    float v = (tid < 32 && idx < K) ? xb[idx] : 0.0f;
    float av = (tid < 32) ? fabsf(v) : 0.0f;
    for (int o = 16; o > 0; o >>= 1)
      av = fmaxf(av, __shfl_xor_sync(0xFFFFFFFF, av, o));
    float d = av / 127.0f;
    if (d < 1e-30f)
      d = 1.0f;
    s_q8[tid] = (int8_t)roundf(v / d);
    if (tid == 0)
      *s_scale = d;
    __syncthreads();

    if (row < N) {
      const uint8_t *blk = W + ((size_t)row * nb + b) * 22;
      float d_w = __half2float(*(const half *)blk);
      uint32_t qh;
      memcpy(&qh, blk + 2, 4);
      const uint8_t *qs = blk + 6;
      float dq = *s_scale;
#pragma unroll
      for (int l = 0; l < 16; l += 4) {
        int xh[4] = {(int)(((qh >> l) << 4) & 0x10),
                     (int)(((qh >> (l + 1)) << 4) & 0x10),
                     (int)(((qh >> (l + 2)) << 4) & 0x10),
                     (int)(((qh >> (l + 3)) << 4) & 0x10)};
        int xpk[4] = {
            ((int)(uint8_t)(int8_t)s_q8[l]) |
                (((int)(uint8_t)(int8_t)s_q8[l + 1]) << 8) |
                (((int)(uint8_t)(int8_t)s_q8[l + 2]) << 16) |
                (((int)(uint8_t)(int8_t)s_q8[l + 3]) << 24),
            ((int)(uint8_t)(int8_t)s_q8[16 + l]) |
                (((int)(uint8_t)(int8_t)s_q8[16 + l + 1]) << 8) |
                (((int)(uint8_t)(int8_t)s_q8[16 + l + 2]) << 16) |
                (((int)(uint8_t)(int8_t)s_q8[16 + l + 3]) << 24),
            ((int)(uint8_t)(int8_t)s_q8[16 + 16 + l]) |
                (((int)(uint8_t)(int8_t)s_q8[16 + 16 + l + 1]) << 8) |
                (((int)(uint8_t)(int8_t)s_q8[16 + 16 + l + 2]) << 16) |
                (((int)(uint8_t)(int8_t)s_q8[16 + 16 + l + 3]) << 24),
            ((int)(uint8_t)(int8_t)s_q8[32 + 16 + l]) |
                (((int)(uint8_t)(int8_t)s_q8[32 + 16 + l + 1]) << 8) |
                (((int)(uint8_t)(int8_t)s_q8[32 + 16 + l + 2]) << 16) |
                (((int)(uint8_t)(int8_t)s_q8[32 + 16 + l + 3]) << 24)};
        int qpk[4];
        qpk[0] = ((qs[l] & 0xF) | xh[0]) | (((qs[l + 1] & 0xF) | xh[1]) << 8) |
                 (((qs[l + 2] & 0xF) | xh[2]) << 16) |
                 (((qs[l + 3] & 0xF) | xh[3]) << 24);
        qpk[1] = (((qs[l] >> 4) & 0xF) | (((qh >> (l + 12)) & 1) << 4)) |
                 ((((qs[l + 1] >> 4) & 0xF) | (((qh >> (l + 1 + 12)) & 1) << 4))
                  << 8) |
                 ((((qs[l + 2] >> 4) & 0xF) | (((qh >> (l + 2 + 12)) & 1) << 4))
                  << 16) |
                 ((((qs[l + 3] >> 4) & 0xF) | (((qh >> (l + 3 + 12)) & 1) << 4))
                  << 24);
        qpk[2] = ((qs[16 + l] & 0xF) | xh[0]) |
                 (((qs[16 + l + 1] & 0xF) | xh[1]) << 8) |
                 (((qs[16 + l + 2] & 0xF) | xh[2]) << 16) |
                 (((qs[16 + l + 3] & 0xF) | xh[3]) << 24);
        qpk[3] =
            (((qs[16 + l] >> 4) & 0xF) | (((qh >> (l + 16 + 12)) & 1) << 4)) |
            ((((qs[16 + l + 1] >> 4) & 0xF) |
              (((qh >> (l + 1 + 16 + 12)) & 1) << 4))
             << 8) |
            ((((qs[16 + l + 2] >> 4) & 0xF) |
              (((qh >> (l + 2 + 16 + 12)) & 1) << 4))
             << 16) |
            ((((qs[16 + l + 3] >> 4) & 0xF) |
              (((qh >> (l + 3 + 16 + 12)) & 1) << 4))
             << 24);
        int xpk_xor[4] = {xpk[0] ^ 0x80808080, xpk[1] ^ 0x80808080,
                          xpk[2] ^ 0x80808080, xpk[3] ^ 0x80808080};
        int sq[4] = {(qpk[0] & 0xFF) + ((qpk[0] >> 8) & 0xFF) +
                         ((qpk[0] >> 16) & 0xFF) + ((qpk[0] >> 24) & 0xFF),
                     (qpk[1] & 0xFF) + ((qpk[1] >> 8) & 0xFF) +
                         ((qpk[1] >> 16) & 0xFF) + ((qpk[1] >> 24) & 0xFF),
                     (qpk[2] & 0xFF) + ((qpk[2] >> 8) & 0xFF) +
                         ((qpk[2] >> 16) & 0xFF) + ((qpk[2] >> 24) & 0xFF),
                     (qpk[3] & 0xFF) + ((qpk[3] >> 8) & 0xFF) +
                         ((qpk[3] >> 16) & 0xFF) + ((qpk[3] >> 24) & 0xFF)};
        int sx[4] = {
            (int)(int8_t)(xpk[0] & 0xFF) + (int)(int8_t)((xpk[0] >> 8) & 0xFF) +
                (int)(int8_t)((xpk[0] >> 16) & 0xFF) +
                (int)(int8_t)((xpk[0] >> 24) & 0xFF),
            (int)(int8_t)(xpk[1] & 0xFF) + (int)(int8_t)((xpk[1] >> 8) & 0xFF) +
                (int)(int8_t)((xpk[1] >> 16) & 0xFF) +
                (int)(int8_t)((xpk[1] >> 24) & 0xFF),
            (int)(int8_t)(xpk[2] & 0xFF) + (int)(int8_t)((xpk[2] >> 8) & 0xFF) +
                (int)(int8_t)((xpk[2] >> 16) & 0xFF) +
                (int)(int8_t)((xpk[2] >> 24) & 0xFF),
            (int)(int8_t)(xpk[3] & 0xFF) + (int)(int8_t)((xpk[3] >> 8) & 0xFF) +
                (int)(int8_t)((xpk[3] >> 16) & 0xFF) +
                (int)(int8_t)((xpk[3] >> 24) & 0xFF)};
#pragma unroll
        for (int k = 0; k < 4; k++) {
          acc = fmaf(d_w * dq,
                     (float)(DP4A_MANUAL(qpk[k], xpk_xor[k]) - 128 * sq[k] -
                             32 * sx[k]),
                     acc);
        }
      }
    }
    __syncthreads();
  }
  if (row < N)
    yb[row] = acc;
}

__global__ void gemv_q4k_dp4a_batch(const uint8_t *__restrict__ x_q8,
                                    const uint8_t *__restrict__ W,
                                    float *__restrict__ y, int N, int K,
                                    int batch, int q8_stride, int out_stride) {
  extern __shared__ int8_t s_q8[];
  int tid = threadIdx.x, row = blockIdx.x * blockDim.x + tid;
  int b_idx = blockIdx.y, nb = (K + 255) / 256;
  float acc = 0.0f;
  const uint8_t *xq_b = x_q8 + (size_t)b_idx * q8_stride;
  float *yb = y + (size_t)b_idx * out_stride;

  for (int b = 0; b < nb; b++) {
    int base = b * 256;
    for (int i = tid; i < 256; i += blockDim.x) {
      int idx = base + i;
      if (idx < K) {
        int q8i = idx / 32, q8o = idx % 32;
        s_q8[i] = (int8_t)xq_b[(size_t)q8i * 34 + 2 + q8o];
      } else
        s_q8[i] = 0;
    }
    __syncthreads();
    if (row < N) {
      const uint8_t *blk = W + ((size_t)row * nb + b) * 144;
      float d = __half2float(*(const half *)blk);
      float dm = __half2float(*(const half *)(blk + 2));
      const uint8_t *sc = blk + 4, *qs = blk + 16;
      int scales[8], mins[8];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        scales[i] = sc[i] & 0x3F;
        mins[i] = sc[i + 4] & 0x3F;
      }
#pragma unroll
      for (int i = 4; i < 8; i++) {
        scales[i] = (sc[i + 4] & 0xF) | ((sc[i - 4] >> 6) << 4);
        mins[i] = (sc[i + 4] >> 4) | ((sc[i] >> 6) << 4);
      }
#pragma unroll
      for (int g = 0; g < 4; g++) {
        float dq0 = __half2float(
            *(const half *)(xq_b + ((size_t)b * 8 + (size_t)g * 2) * 34));
        float dq1 = __half2float(
            *(const half *)(xq_b + ((size_t)b * 8 + (size_t)g * 2 + 1) * 34));
        float f0 = d * dq0, f1 = d * dq1;
        int se = scales[2 * g], me = mins[2 * g], so = scales[2 * g + 1],
            mo = mins[2 * g + 1];
        int s_e = 0, s_o = 0, x_e = 0, x_o = 0;
#pragma unroll
        for (int l = 0; l < 32; l += 4) {
          int qb = *(const int *)(qs + (size_t)g * 32 + l);
          int qev = (qb & 0xF) | (((qb >> 8) & 0xF) << 8) |
                    (((qb >> 16) & 0xF) << 16) | (((qb >> 24) & 0xF) << 24);
          int qod = ((qb >> 4) & 0xF) | (((qb >> 12) & 0xF) << 8) |
                    (((qb >> 20) & 0xF) << 16) | (((qb >> 28) & 0xF) << 24);
          int xev =
              ((int)(uint8_t)(int8_t)s_q8[(size_t)g * 64 + l]) |
              (((int)(uint8_t)(int8_t)s_q8[(size_t)g * 64 + l + 1]) << 8) |
              (((int)(uint8_t)(int8_t)s_q8[(size_t)g * 64 + l + 2]) << 16) |
              (((int)(uint8_t)(int8_t)s_q8[(size_t)g * 64 + l + 3]) << 24);
          int xod =
              ((int)(uint8_t)(int8_t)s_q8[(size_t)g * 64 + 32 + l]) |
              (((int)(uint8_t)(int8_t)s_q8[(size_t)g * 64 + 32 + l + 1]) << 8) |
              (((int)(uint8_t)(int8_t)s_q8[(size_t)g * 64 + 32 + l + 2])
               << 16) |
              (((int)(uint8_t)(int8_t)s_q8[(size_t)g * 64 + 32 + l + 3]) << 24);
          int xse = (int)(int8_t)s_q8[(size_t)g * 64 + l] +
                    (int)(int8_t)s_q8[(size_t)g * 64 + l + 1] +
                    (int)(int8_t)s_q8[(size_t)g * 64 + l + 2] +
                    (int)(int8_t)s_q8[(size_t)g * 64 + l + 3];
          int xso = (int)(int8_t)s_q8[(size_t)g * 64 + 32 + l] +
                    (int)(int8_t)s_q8[(size_t)g * 64 + 32 + l + 1] +
                    (int)(int8_t)s_q8[(size_t)g * 64 + 32 + l + 2] +
                    (int)(int8_t)s_q8[(size_t)g * 64 + 32 + l + 3];
          int xev_xor = xev ^ 0x80808080, xod_xor = xod ^ 0x80808080;
          int sum_qev = (qev & 0xFF) + ((qev >> 8) & 0xFF) +
                        ((qev >> 16) & 0xFF) + ((qev >> 24) & 0xFF);
          int sum_qod = (qod & 0xFF) + ((qod >> 8) & 0xFF) +
                        ((qod >> 16) & 0xFF) + ((qod >> 24) & 0xFF);
          s_e += DP4A_MANUAL(qev, xev_xor) - 128 * sum_qev;
          s_o += DP4A_MANUAL(qod, xod_xor) - 128 * sum_qod;
          x_e += xse;
          x_o += xso;
        }
        acc += f0 * se * s_e - dq0 * dm * me * x_e + f1 * so * s_o -
               dq1 * dm * mo * x_o;
      }
    }
    __syncthreads();
  }
  if (row < N)
    yb[row] = acc;
}

__global__ void gemv_q6k_dp4a_batch(const uint8_t *__restrict__ x_q8,
                                    const uint8_t *__restrict__ W,
                                    float *__restrict__ y, int N, int K,
                                    int batch, int q8_stride, int out_stride) {
  extern __shared__ int8_t s_q8[];
  int tid = threadIdx.x, row = blockIdx.x * blockDim.x + tid;
  int b_idx = blockIdx.y, nb = (K + 255) / 256;
  float acc = 0.0f;
  const uint8_t *xq_b = x_q8 + (size_t)b_idx * q8_stride;
  float *yb = y + (size_t)b_idx * out_stride;

  for (int b = 0; b < nb; b++) {
    int base = b * 256;
    for (int i = tid; i < 256; i += blockDim.x) {
      int idx = base + i;
      if (idx < K) {
        int q8i = idx / 32, q8o = idx % 32;
        s_q8[i] = (int8_t)xq_b[(size_t)q8i * 34 + 2 + q8o];
      } else
        s_q8[i] = 0;
    }
    __syncthreads();
    if (row < N) {
      const uint8_t *blk = W + ((size_t)row * nb + b) * 210;
      float d = __half2float(*(const half *)(blk + 208));
      const uint8_t *ql = blk, *qh = blk + 128;
      const int8_t *scales = (const int8_t *)(blk + 192);
      for (int nsg = 0; nsg < 2; nsg++) {
        int voff = nsg * 128;
        const uint8_t *ql_sg = ql + (size_t)nsg * 64,
                      *qh_sg = qh + (size_t)nsg * 32;
        size_t q8_base = (size_t)b * 8 + (size_t)nsg * 4;
        float dq0 = __half2float(*(const half *)(xq_b + q8_base * 34));
        float dq1 = __half2float(*(const half *)(xq_b + (q8_base + 1) * 34));
        float dq2 = __half2float(*(const half *)(xq_b + (q8_base + 2) * 34));
        float dq3 = __half2float(*(const half *)(xq_b + (q8_base + 3) * 34));
        int dp[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}},
            sumq[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}},
            sumx[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
#pragma unroll
        for (int l = 0; l < 32; l += 4) {
          int is = l / 16;
          int q_lo0 = (int)ql_sg[l] | ((int)ql_sg[l + 1] << 8) |
                      ((int)ql_sg[l + 2] << 16) | ((int)ql_sg[l + 3] << 24);
          int q_lo1 = (int)ql_sg[32 + l] | ((int)ql_sg[32 + l + 1] << 8) |
                      ((int)ql_sg[32 + l + 2] << 16) |
                      ((int)ql_sg[32 + l + 3] << 24);
          int qh_int = (int)qh_sg[l] | ((int)qh_sg[l + 1] << 8) |
                       ((int)qh_sg[l + 2] << 16) | ((int)qh_sg[l + 3] << 24);
          int sg_qpk[4];
          sg_qpk[0] =
              ((q_lo0 & 0xF) | ((qh_int & 0x3) << 4)) |
              (((q_lo0 >> 8) & 0xF) | (((qh_int >> 8) & 0x3) << 4)) << 8 |
              (((q_lo0 >> 16) & 0xF) | (((qh_int >> 16) & 0x3) << 4)) << 16 |
              (((q_lo0 >> 24) & 0xF) | (((qh_int >> 24) & 0x3) << 4)) << 24;
          sg_qpk[1] =
              ((q_lo1 & 0xF) | (((qh_int >> 2) & 0x3) << 4)) |
              (((q_lo1 >> 8) & 0xF) | (((qh_int >> 10) & 0x3) << 4)) << 8 |
              (((q_lo1 >> 16) & 0xF) | (((qh_int >> 18) & 0x3) << 4)) << 16 |
              (((q_lo1 >> 24) & 0xF) | (((qh_int >> 26) & 0x3) << 4)) << 24;
          sg_qpk[2] =
              (((q_lo0 >> 4) & 0xF) | (((qh_int >> 4) & 0x3) << 4)) |
              (((q_lo0 >> 12) & 0xF) | (((qh_int >> 12) & 0x3) << 4)) << 8 |
              (((q_lo0 >> 20) & 0xF) | (((qh_int >> 20) & 0x3) << 4)) << 16 |
              (((q_lo0 >> 28) & 0xF) | (((qh_int >> 28) & 0x3) << 4)) << 24;
          sg_qpk[3] =
              (((q_lo1 >> 4) & 0xF) | (((qh_int >> 6) & 0x3) << 4)) |
              (((q_lo1 >> 12) & 0xF) | (((qh_int >> 14) & 0x3) << 4)) << 8 |
              (((q_lo1 >> 20) & 0xF) | (((qh_int >> 22) & 0x3) << 4)) << 16 |
              (((q_lo1 >> 28) & 0xF) | (((qh_int >> 30) & 0x3) << 4)) << 24;
          int x_off[4] = {voff + l, voff + 32 + l, voff + 64 + l,
                          voff + 96 + l};
#pragma unroll
          for (int sg = 0; sg < 4; sg++) {
            int xpk = ((int)(uint8_t)(int8_t)s_q8[x_off[sg]]) |
                      (((int)(uint8_t)(int8_t)s_q8[x_off[sg] + 1]) << 8) |
                      (((int)(uint8_t)(int8_t)s_q8[x_off[sg] + 2]) << 16) |
                      (((int)(uint8_t)(int8_t)s_q8[x_off[sg] + 3]) << 24);
            int xpk_xor = xpk ^ 0x80808080;
            int sq = (sg_qpk[sg] & 0xFF) + ((sg_qpk[sg] >> 8) & 0xFF) +
                     ((sg_qpk[sg] >> 16) & 0xFF) + ((sg_qpk[sg] >> 24) & 0xFF);
            int sx = (int)(int8_t)(xpk & 0xFF) +
                     (int)(int8_t)((xpk >> 8) & 0xFF) +
                     (int)(int8_t)((xpk >> 16) & 0xFF) +
                     (int)(int8_t)((xpk >> 24) & 0xFF);
            dp[is][sg] += DP4A_MANUAL(sg_qpk[sg], xpk_xor);
            sumq[is][sg] += sq;
            sumx[is][sg] += sx;
          }
        }
        float dq_sg[4] = {dq0, dq1, dq2, dq3};
#pragma unroll
        for (int is = 0; is < 2; is++) {
          float s0 = (float)scales[nsg * 8 + is + 0],
                s1 = (float)scales[nsg * 8 + is + 2],
                s2 = (float)scales[nsg * 8 + is + 4],
                s3 = (float)scales[nsg * 8 + is + 6];
          float ss[4] = {s0, s1, s2, s3};
#pragma unroll
          for (int sg = 0; sg < 4; sg++)
            acc = fmaf(
                d * ss[sg] * dq_sg[sg],
                (float)(dp[is][sg] - 128 * sumq[is][sg] - 32 * sumx[is][sg]),
                acc);
        }
      }
    }
    __syncthreads();
  }
  if (row < N)
    yb[row] = acc;
}

__global__ void gemv_q5k_dp4a_batch(const uint8_t *__restrict__ x_q8,
                                    const uint8_t *__restrict__ W,
                                    float *__restrict__ y, int N, int K,
                                    int batch, int q8_stride, int out_stride) {
  extern __shared__ int8_t s_q8[];
  int tid = threadIdx.x, row = blockIdx.x * blockDim.x + tid;
  int b_idx = blockIdx.y, nb = (K + 31) / 32;
  float acc = 0.0f;
  const uint8_t *xq_b = x_q8 + (size_t)b_idx * q8_stride;
  float *yb = y + (size_t)b_idx * out_stride;

  for (int b = 0; b < nb; b++) {
    int base = b * 32;
    for (int i = tid; i < 32; i += blockDim.x) {
      int idx = base + i;
      if (idx < K) {
        int q8i = idx / 32, q8o = idx % 32;
        s_q8[i] = (int8_t)xq_b[(size_t)q8i * 34 + 2 + q8o];
      } else
        s_q8[i] = 0;
    }
    __syncthreads();
    if (row < N) {
      const uint8_t *blk = W + ((size_t)row * nb + b) * 22;
      float d = __half2float(*(const half *)blk);
      uint32_t qh;
      memcpy(&qh, blk + 2, 4);
      const uint8_t *qs = blk + 6;
      float dq = __half2float(*(const half *)(xq_b + (size_t)b * 34));
#pragma unroll
      for (int l = 0; l < 16; l += 4) {
        int xh[4] = {(int)(((qh >> l) << 4) & 0x10),
                     (int)(((qh >> (l + 1)) << 4) & 0x10),
                     (int)(((qh >> (l + 2)) << 4) & 0x10),
                     (int)(((qh >> (l + 3)) << 4) & 0x10)};
        int xpk[4] = {
            ((int)(uint8_t)(int8_t)s_q8[l]) |
                (((int)(uint8_t)(int8_t)s_q8[l + 1]) << 8) |
                (((int)(uint8_t)(int8_t)s_q8[l + 2]) << 16) |
                (((int)(uint8_t)(int8_t)s_q8[l + 3]) << 24),
            ((int)(uint8_t)(int8_t)s_q8[16 + l]) |
                (((int)(uint8_t)(int8_t)s_q8[16 + l + 1]) << 8) |
                (((int)(uint8_t)(int8_t)s_q8[16 + l + 2]) << 16) |
                (((int)(uint8_t)(int8_t)s_q8[16 + l + 3]) << 24),
            ((int)(uint8_t)(int8_t)s_q8[16 + 16 + l]) |
                (((int)(uint8_t)(int8_t)s_q8[16 + 16 + l + 1]) << 8) |
                (((int)(uint8_t)(int8_t)s_q8[16 + 16 + l + 2]) << 16) |
                (((int)(uint8_t)(int8_t)s_q8[16 + 16 + l + 3]) << 24),
            ((int)(uint8_t)(int8_t)s_q8[32 + 16 + l]) |
                (((int)(uint8_t)(int8_t)s_q8[32 + 16 + l + 1]) << 8) |
                (((int)(uint8_t)(int8_t)s_q8[32 + 16 + l + 2]) << 16) |
                (((int)(uint8_t)(int8_t)s_q8[32 + 16 + l + 3]) << 24)};
        int qpk[4];
        qpk[0] = ((qs[l] & 0xF) | xh[0]) | (((qs[l + 1] & 0xF) | xh[1]) << 8) |
                 (((qs[l + 2] & 0xF) | xh[2]) << 16) |
                 (((qs[l + 3] & 0xF) | xh[3]) << 24);
        qpk[1] = (((qs[l] >> 4) & 0xF) | (((qh >> (l + 12)) & 1) << 4)) |
                 ((((qs[l + 1] >> 4) & 0xF) | (((qh >> (l + 1 + 12)) & 1) << 4))
                  << 8) |
                 ((((qs[l + 2] >> 4) & 0xF) | (((qh >> (l + 2 + 12)) & 1) << 4))
                  << 16) |
                 ((((qs[l + 3] >> 4) & 0xF) | (((qh >> (l + 3 + 12)) & 1) << 4))
                  << 24);
        qpk[2] = ((qs[16 + l] & 0xF) | xh[0]) |
                 (((qs[16 + l + 1] & 0xF) | xh[1]) << 8) |
                 (((qs[16 + l + 2] & 0xF) | xh[2]) << 16) |
                 (((qs[16 + l + 3] & 0xF) | xh[3]) << 24);
        qpk[3] =
            (((qs[16 + l] >> 4) & 0xF) | (((qh >> (l + 16 + 12)) & 1) << 4)) |
            ((((qs[16 + l + 1] >> 4) & 0xF) |
              (((qh >> (l + 1 + 16 + 12)) & 1) << 4))
             << 8) |
            ((((qs[16 + l + 2] >> 4) & 0xF) |
              (((qh >> (l + 2 + 16 + 12)) & 1) << 4))
             << 16) |
            ((((qs[16 + l + 3] >> 4) & 0xF) |
              (((qh >> (l + 3 + 16 + 12)) & 1) << 4))
             << 24);
        int xpk_xor[4] = {xpk[0] ^ 0x80808080, xpk[1] ^ 0x80808080,
                          xpk[2] ^ 0x80808080, xpk[3] ^ 0x80808080};
        int sq[4] = {(qpk[0] & 0xFF) + ((qpk[0] >> 8) & 0xFF) +
                         ((qpk[0] >> 16) & 0xFF) + ((qpk[0] >> 24) & 0xFF),
                     (qpk[1] & 0xFF) + ((qpk[1] >> 8) & 0xFF) +
                         ((qpk[1] >> 16) & 0xFF) + ((qpk[1] >> 24) & 0xFF),
                     (qpk[2] & 0xFF) + ((qpk[2] >> 8) & 0xFF) +
                         ((qpk[2] >> 16) & 0xFF) + ((qpk[2] >> 24) & 0xFF),
                     (qpk[3] & 0xFF) + ((qpk[3] >> 8) & 0xFF) +
                         ((qpk[3] >> 16) & 0xFF) + ((qpk[3] >> 24) & 0xFF)};
        int sx[4] = {
            (int)(int8_t)(xpk[0] & 0xFF) + (int)(int8_t)((xpk[0] >> 8) & 0xFF) +
                (int)(int8_t)((xpk[0] >> 16) & 0xFF) +
                (int)(int8_t)((xpk[0] >> 24) & 0xFF),
            (int)(int8_t)(xpk[1] & 0xFF) + (int)(int8_t)((xpk[1] >> 8) & 0xFF) +
                (int)(int8_t)((xpk[1] >> 16) & 0xFF) +
                (int)(int8_t)((xpk[1] >> 24) & 0xFF),
            (int)(int8_t)(xpk[2] & 0xFF) + (int)(int8_t)((xpk[2] >> 8) & 0xFF) +
                (int)(int8_t)((xpk[2] >> 16) & 0xFF) +
                (int)(int8_t)((xpk[2] >> 24) & 0xFF),
            (int)(int8_t)(xpk[3] & 0xFF) + (int)(int8_t)((xpk[3] >> 8) & 0xFF) +
                (int)(int8_t)((xpk[3] >> 16) & 0xFF) +
                (int)(int8_t)((xpk[3] >> 24) & 0xFF)};
#pragma unroll
        for (int sg = 0; sg < 4; sg++)
          acc = fmaf(d * dq,
                     (float)(DP4A_MANUAL(qpk[sg], xpk_xor[sg]) - 128 * sq[sg] -
                             16 * sx[sg]),
                     acc);
      }
    }
    __syncthreads();
  }
  if (row < N)
    yb[row] = acc;
}

// === Fused Q+K GEMV + RoPE kernel ===

__global__ void gemv_qk_rope_q4k_dp4a_fused(const float *__restrict__ x,
                                            const uint8_t *__restrict__ W_q,
                                            const uint8_t *__restrict__ W_k,
                                            float *__restrict__ y_q,
                                            float *__restrict__ y_k, int N_q,
                                            int N_k, int K, int nq, int nk,
                                            int hd, float theta) {
  extern __shared__ char smem[];
  float *s_in = (float *)smem;
  int8_t *s_q8 = (int8_t *)(smem + 256 * sizeof(float));
  float *s_scales = (float *)(smem + 256 * sizeof(float) + 256);
  float *s_q_out = (float *)(smem + 256 * sizeof(float) + 256 + 32);
  float *s_k_out = s_q_out + N_q;

  int tid = threadIdx.x;
  int row = blockIdx.x * blockDim.x + tid;
  int nb = (K + 255) / 256;
  int p = g_dev_pos;

  float acc_q = 0.0f;
  float acc_k = 0.0f;

  for (int b = 0; b < nb; b++) {
    int base = b * 256;
    for (int i = tid; i < 256; i += blockDim.x) {
      int idx = base + i;
      s_in[i] = (idx < K) ? x[idx] : 0.0f;
    }

    int sub = tid / 32, lane = tid & 31;
    float v = s_in[sub * 32 + lane], av = fabsf(v);
    for (int o = 16; o > 0; o >>= 1)
      av = fmaxf(av, __shfl_xor_sync(0xFFFFFFFF, av, o));
    float d_q8 = av / 127.0f;
    if (d_q8 < 1e-30f)
      d_q8 = 1.0f;
    s_q8[sub * 32 + lane] = (int8_t)roundf(v / d_q8);
    if (lane == 0)
      s_scales[sub] = d_q8;

    __syncthreads();

    if (row < N_q) {
      const uint8_t *blk_q = W_q + ((size_t)row * nb + b) * 144;
      float d_wq = __half2float(*(const half *)blk_q);
      float dmq = __half2float(*(const half *)(blk_q + 2));
      const uint8_t *sc_q = blk_q + 4, *qs_q = blk_q + 16;
      int scales_q[8], mins_q[8];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        scales_q[i] = sc_q[i] & 0x3F;
        mins_q[i] = sc_q[i + 4] & 0x3F;
      }
#pragma unroll
      for (int i = 4; i < 8; i++) {
        scales_q[i] = (sc_q[i + 4] & 0xF) | ((sc_q[i - 4] >> 6) << 4);
        mins_q[i] = (sc_q[i + 4] >> 4) | ((sc_q[i] >> 6) << 4);
      }
#pragma unroll
      for (int g = 0; g < 4; g++) {
        float dq0 = s_scales[2 * g], dq1 = s_scales[2 * g + 1];
        float f0 = d_wq * dq0, f1 = d_wq * dq1;
        int se = scales_q[2 * g], me = mins_q[2 * g];
        int so = scales_q[2 * g + 1], mo = mins_q[2 * g + 1];
        int s_e = 0, s_o = 0, x_e = 0, x_o = 0;
#pragma unroll
        for (int l = 0; l < 32; l += 4) {
          int qb = *(const int *)(qs_q + (size_t)g * 32 + l);
          int qev = (qb & 0xF) | (((qb >> 8) & 0xF) << 8) |
                    (((qb >> 16) & 0xF) << 16) | (((qb >> 24) & 0xF) << 24);
          int qod = ((qb >> 4) & 0xF) | (((qb >> 12) & 0xF) << 8) |
                    (((qb >> 20) & 0xF) << 16) | (((qb >> 28) & 0xF) << 24);
          int xev =
              ((int)(uint8_t)(int8_t)s_q8[(size_t)g * 64 + l]) |
              (((int)(uint8_t)(int8_t)s_q8[(size_t)g * 64 + l + 1]) << 8) |
              (((int)(uint8_t)(int8_t)s_q8[(size_t)g * 64 + l + 2]) << 16) |
              (((int)(uint8_t)(int8_t)s_q8[(size_t)g * 64 + l + 3]) << 24);
          int xod =
              ((int)(uint8_t)(int8_t)s_q8[(size_t)g * 64 + 32 + l]) |
              (((int)(uint8_t)(int8_t)s_q8[(size_t)g * 64 + 32 + l + 1]) << 8) |
              (((int)(uint8_t)(int8_t)s_q8[(size_t)g * 64 + 32 + l + 2])
               << 16) |
              (((int)(uint8_t)(int8_t)s_q8[(size_t)g * 64 + 32 + l + 3]) << 24);
          int xse = (int)(int8_t)s_q8[(size_t)g * 64 + l] +
                    (int)(int8_t)s_q8[(size_t)g * 64 + l + 1] +
                    (int)(int8_t)s_q8[(size_t)g * 64 + l + 2] +
                    (int)(int8_t)s_q8[(size_t)g * 64 + l + 3];
          int xso = (int)(int8_t)s_q8[(size_t)g * 64 + 32 + l] +
                    (int)(int8_t)s_q8[(size_t)g * 64 + 32 + l + 1] +
                    (int)(int8_t)s_q8[(size_t)g * 64 + 32 + l + 2] +
                    (int)(int8_t)s_q8[(size_t)g * 64 + 32 + l + 3];
          int xev_xor = xev ^ 0x80808080, xod_xor = xod ^ 0x80808080;
          int sum_qev = (qev & 0xFF) + ((qev >> 8) & 0xFF) +
                        ((qev >> 16) & 0xFF) + ((qev >> 24) & 0xFF);
          int sum_qod = (qod & 0xFF) + ((qod >> 8) & 0xFF) +
                        ((qod >> 16) & 0xFF) + ((qod >> 24) & 0xFF);
          s_e += DP4A_MANUAL(qev, xev_xor) - 128 * sum_qev;
          s_o += DP4A_MANUAL(qod, xod_xor) - 128 * sum_qod;
          x_e += xse;
          x_o += xso;
        }
        acc_q += f0 * se * s_e - dq0 * dmq * me * x_e + f1 * so * s_o -
                 dq1 * dmq * mo * x_o;
      }
    }

    if (row < N_k) {
      const uint8_t *blk_k = W_k + ((size_t)row * nb + b) * 144;
      float d_wk = __half2float(*(const half *)blk_k);
      float dmk = __half2float(*(const half *)(blk_k + 2));
      const uint8_t *sc_k = blk_k + 4, *qs_k = blk_k + 16;
      int scales_k[8], mins_k[8];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        scales_k[i] = sc_k[i] & 0x3F;
        mins_k[i] = sc_k[i + 4] & 0x3F;
      }
#pragma unroll
      for (int i = 4; i < 8; i++) {
        scales_k[i] = (sc_k[i + 4] & 0xF) | ((sc_k[i - 4] >> 6) << 4);
        mins_k[i] = (sc_k[i + 4] >> 4) | ((sc_k[i] >> 6) << 4);
      }
#pragma unroll
      for (int g = 0; g < 4; g++) {
        float dq0 = s_scales[2 * g], dq1 = s_scales[2 * g + 1];
        float f0 = d_wk * dq0, f1 = d_wk * dq1;
        int se = scales_k[2 * g], me = mins_k[2 * g];
        int so = scales_k[2 * g + 1], mo = mins_k[2 * g + 1];
        int s_e = 0, s_o = 0, x_e = 0, x_o = 0;
#pragma unroll
        for (int l = 0; l < 32; l += 4) {
          int qb = *(const int *)(qs_k + (size_t)g * 32 + l);
          int qev = (qb & 0xF) | (((qb >> 8) & 0xF) << 8) |
                    (((qb >> 16) & 0xF) << 16) | (((qb >> 24) & 0xF) << 24);
          int qod = ((qb >> 4) & 0xF) | (((qb >> 12) & 0xF) << 8) |
                    (((qb >> 20) & 0xF) << 16) | (((qb >> 28) & 0xF) << 24);
          int xev =
              ((int)(uint8_t)(int8_t)s_q8[(size_t)g * 64 + l]) |
              (((int)(uint8_t)(int8_t)s_q8[(size_t)g * 64 + l + 1]) << 8) |
              (((int)(uint8_t)(int8_t)s_q8[(size_t)g * 64 + l + 2]) << 16) |
              (((int)(uint8_t)(int8_t)s_q8[(size_t)g * 64 + l + 3]) << 24);
          int xod =
              ((int)(uint8_t)(int8_t)s_q8[(size_t)g * 64 + 32 + l]) |
              (((int)(uint8_t)(int8_t)s_q8[(size_t)g * 64 + 32 + l + 1]) << 8) |
              (((int)(uint8_t)(int8_t)s_q8[(size_t)g * 64 + 32 + l + 2])
               << 16) |
              (((int)(uint8_t)(int8_t)s_q8[(size_t)g * 64 + 32 + l + 3]) << 24);
          int xse = (int)(int8_t)s_q8[(size_t)g * 64 + l] +
                    (int)(int8_t)s_q8[(size_t)g * 64 + l + 1] +
                    (int)(int8_t)s_q8[(size_t)g * 64 + l + 2] +
                    (int)(int8_t)s_q8[(size_t)g * 64 + l + 3];
          int xso = (int)(int8_t)s_q8[(size_t)g * 64 + 32 + l] +
                    (int)(int8_t)s_q8[(size_t)g * 64 + 32 + l + 1] +
                    (int)(int8_t)s_q8[(size_t)g * 64 + 32 + l + 2] +
                    (int)(int8_t)s_q8[(size_t)g * 64 + 32 + l + 3];
          int xev_xor = xev ^ 0x80808080, xod_xor = xod ^ 0x80808080;
          int sum_qev = (qev & 0xFF) + ((qev >> 8) & 0xFF) +
                        ((qev >> 16) & 0xFF) + ((qev >> 24) & 0xFF);
          int sum_qod = (qod & 0xFF) + ((qod >> 8) & 0xFF) +
                        ((qod >> 16) & 0xFF) + ((qod >> 24) & 0xFF);
          s_e += DP4A_MANUAL(qev, xev_xor) - 128 * sum_qev;
          s_o += DP4A_MANUAL(qod, xod_xor) - 128 * sum_qod;
          x_e += xse;
          x_o += xso;
        }
        acc_k += f0 * se * s_e - dq0 * dmk * me * x_e + f1 * so * s_o -
                 dq1 * dmk * mo * x_o;
      }
    }
    __syncthreads();
  }

  if (row < N_q)
    s_q_out[row] = acc_q;
  if (row < N_k)
    s_k_out[row] = acc_k;
  __syncthreads();

  int hd2 = hd / 2;
  int total_pairs = nq * hd2 + nk * hd2;
  int pairs_per_thread = (total_pairs + blockDim.x - 1) / blockDim.x;
  for (int pi = 0; pi < pairs_per_thread; pi++) {
    int pair_idx = tid * pairs_per_thread + pi;
    if (pair_idx >= total_pairs)
      break;
    int q_pairs = nq * hd2;
    if (pair_idx < q_pairs) {
      int h = pair_idx / hd2;
      int i = pair_idx % hd2;
      float a = s_q_out[h * hd + i];
      float b = s_q_out[h * hd + i + hd2];
      float f = powf(theta, -2.0f * (float)i / hd);
      float cs = cosf((float)p * f), sn = sinf((float)p * f);
      y_q[h * hd + i] = a * cs - b * sn;
      y_q[h * hd + i + hd2] = a * sn + b * cs;
    } else {
      int kp = pair_idx - q_pairs;
      int h = kp / hd2;
      int i = kp % hd2;
      float a = s_k_out[h * hd + i];
      float b = s_k_out[h * hd + i + hd2];
      float f = powf(theta, -2.0f * (float)i / hd);
      float cs = cosf((float)p * f), sn = sinf((float)p * f);
      y_k[h * hd + i] = a * cs - b * sn;
      y_k[h * hd + i + hd2] = a * sn + b * cs;
    }
  }
}

// === Other kernels ===

__global__ void add_k(float *y, const float *b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] += b[i];
}

__global__ void add_k_batch(float *y, const float *b, int n, int batch,
                            int stride) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int b_idx = blockIdx.y;
  if (i < n)
    y[(size_t)b_idx * stride + i] += b[i];
}

__global__ void silu_mul_k(float *g, const float *u, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    g[i] = g[i] / (1.0f + expf(-g[i])) * u[i];
}

__global__ void silu_mul_batch_k(float *g, const float *u, int n, int batch,
                                 int stride) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int b_idx = blockIdx.y;
  if (i < n) {
    float *gb = g + (size_t)b_idx * stride;
    const float *ub = u + (size_t)b_idx * stride;
    gb[i] = gb[i] / (1.0f + expf(-gb[i])) * ub[i];
  }
}

__global__ void add_residual_batch_k(float *dst, const float *src, int n,
                                     int batch, int dst_stride,
                                     int src_stride) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int b_idx = blockIdx.y;
  if (i < n) {
    float *db = dst + (size_t)b_idx * dst_stride;
    const float *sb = src + (size_t)b_idx * src_stride;
    db[i] += sb[i];
  }
}

__global__ void rope_k(float *q, float *k, int nq, int nk, int hd,
                       float theta) {
  int p = g_dev_pos;
  int i = threadIdx.x;
  float f = powf(theta, -2.0f * (float)i / hd);
  float cs = cosf((float)p * f), sn = sinf((float)p * f);
  for (int h = 0; h < nq; h++) {
    float *qh = q + (size_t)h * hd;
    float v0 = qh[i], v1 = qh[i + hd / 2];
    qh[i] = v0 * cs - v1 * sn;
    qh[i + hd / 2] = v0 * sn + v1 * cs;
  }
  for (int h = 0; h < nk; h++) {
    float *kh = k + (size_t)h * hd;
    float v0 = kh[i], v1 = kh[i + hd / 2];
    kh[i] = v0 * cs - v1 * sn;
    kh[i + hd / 2] = v0 * sn + v1 * cs;
  }
}

__global__ void attn_k(float *o, const float *q, const half *Kc, const half *Vc,
                       int p, int g, int hd, int nk) {
  extern __shared__ float ss[];
  int t = threadIdx.x, hq = blockIdx.x, kg = hq / g;
  const float scale = 1.0f / sqrtf((float)hd);
  for (int s = t; s <= p; s += blockDim.x) {
    float sc = 0;
    for (int d = 0; d < hd; d++)
      sc += q[(size_t)hq * hd + d] *
            __half2float(Kc[(size_t)s * nk * hd + (size_t)kg * hd + d]);
    ss[s] = sc * scale;
  }
  __syncthreads();
  if (t == 0) {
    float mv = ss[0];
    for (int s = 1; s <= p; s++)
      if (ss[s] > mv)
        mv = ss[s];
    float su = 0;
    for (int s = 0; s <= p; s++) {
      ss[s] = expf(ss[s] - mv);
      su += ss[s];
    }
    float iv = 1.0f / su;
    for (int s = 0; s <= p; s++)
      ss[s] *= iv;
  }
  __syncthreads();
  for (int d = t; d < hd; d += blockDim.x) {
    float v = 0;
    for (int s = 0; s <= p; s++)
      v += ss[s] * __half2float(Vc[(size_t)s * nk * hd + (size_t)kg * hd + d]);
    o[(size_t)hq * hd + d] = v;
  }
}

__global__ void fp32_to_fp16_k(const float *src, half *dst, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    dst[i] = __float2half(src[i]);
}

__global__ void embed_q4k_k(const uint8_t *emb_table, int tid, float *out,
                            int ne) {
  int nb = (ne + 255) / 256;
  const uint8_t *blk = emb_table + (size_t)tid * nb * 144;
  for (int b = blockIdx.x; b < nb; b += gridDim.x) {
    const uint8_t *blk_b = blk + b * 144;
    float d = __half2float(*(const half *)blk_b);
    float dmin = __half2float(*(const half *)(blk_b + 2));
    const uint8_t *sc = blk_b + 4, *qs = blk_b + 16;
    int scales[8], mins[8];
    for (int i = 0; i < 4; i++) {
      scales[i] = sc[i] & 0x3F;
      mins[i] = sc[i + 4] & 0x3F;
    }
    for (int i = 4; i < 8; i++) {
      scales[i] = (sc[i + 4] & 0xF) | ((sc[i - 4] >> 6) << 4);
      mins[i] = (sc[i + 4] >> 4) | ((sc[i] >> 6) << 4);
    }
    for (int g = 0; g < 4; g++) {
      float d1 = d * (float)scales[2 * g], m1 = dmin * (float)mins[2 * g];
      float d2 = d * (float)scales[2 * g + 1],
            m2 = dmin * (float)mins[2 * g + 1];
      for (int l = 0; l < 32; l++) {
        int idx_lo = b * 256 + g * 64 + l, idx_hi = b * 256 + g * 64 + 32 + l;
        if (idx_lo >= ne || idx_hi >= ne)
          continue;
        int qb = qs[g * 32 + l];
        out[idx_lo] = d1 * (float)(qb & 0xF) - m1;
        out[idx_hi] = d2 * (float)(qb >> 4) - m2;
      }
    }
  }
}

__global__ void embed_q6k_k(const uint8_t *emb_table, int tid, float *out,
                            int ne) {
  int nb = ne / 256;
  const uint8_t *blk = emb_table + (size_t)tid * nb * 210;
  for (int b = blockIdx.x; b < nb; b += gridDim.x) {
    const uint8_t *blk_b = blk + b * 210;
    float d = __half2float(*(const half *)(blk_b + 208));
    const uint8_t *ql = blk_b, *qh = blk_b + 128;
    const int8_t *sc = (const int8_t *)(blk_b + 192);
    for (int nsg = 0; nsg < 2; nsg++) {
      int voff = b * 256 + nsg * 128;
      const uint8_t *ql_sg = ql + nsg * 64, *qh_sg = qh + nsg * 32;
      for (int l = 0; l < 32; l++) {
        int is = l / 16;
        int q1 = (int)((ql_sg[l] & 0xF) | ((qh_sg[l] & 0x3) << 4)) - 32;
        int q2 =
            (int)((ql_sg[l + 32] & 0xF) | (((qh_sg[l] >> 2) & 0x3) << 4)) - 32;
        int q3 = (int)((ql_sg[l] >> 4) | (((qh_sg[l] >> 4) & 0x3) << 4)) - 32;
        int q4 =
            (int)((ql_sg[l + 32] >> 4) | (((qh_sg[l] >> 6) & 0x3) << 4)) - 32;
        float s1 = (float)sc[nsg * 8 + is + 0],
              s2 = (float)sc[nsg * 8 + is + 2];
        float s3 = (float)sc[nsg * 8 + is + 4],
              s4 = (float)sc[nsg * 8 + is + 6];
        if (voff + l < ne)
          out[voff + l] = d * s1 * (float)q1;
        if (voff + 32 + l < ne)
          out[voff + 32 + l] = d * s2 * (float)q2;
        if (voff + 64 + l < ne)
          out[voff + 64 + l] = d * s3 * (float)q3;
        if (voff + 96 + l < ne)
          out[voff + 96 + l] = d * s4 * (float)q4;
      }
    }
  }
}

__global__ void embed_q5k_k(const uint8_t *emb_table, int tid, float *out,
                            int ne) {
  int nb = (ne + 31) / 32;
  const uint8_t *blk = emb_table + (size_t)tid * nb * 22;
  for (int b = blockIdx.x; b < nb; b += gridDim.x) {
    const uint8_t *blk_b = blk + b * 22;
    float d = __half2float(*(const half *)blk_b);
    uint32_t qh;
    memcpy(&qh, blk_b + 2, 4);
    const uint8_t *qs = blk_b + 6;
    for (int j = 0; j < 16; j++) {
      int xh0 = ((qh >> j) << 4) & 0x10, xh1 = ((qh >> (j + 12))) & 0x10;
      int idx0 = b * 32 + j, idx1 = b * 32 + 16 + j;
      if (idx0 < ne)
        out[idx0] = d * (float)(((qs[j] & 0xF) | xh0) - 16);
      if (idx1 < ne)
        out[idx1] = d * (float)(((qs[j] >> 4) | xh1) - 16);
    }
  }
}

__global__ void embed_q8k_k(const uint8_t *emb_table, int tid, float *out,
                            int ne) {
  int nb = (ne + 31) / 32;
  const uint8_t *blk = emb_table + (size_t)tid * nb * 34;
  for (int b = blockIdx.x; b < nb; b += gridDim.x) {
    const uint8_t *blk_b = blk + b * 34;
    float d = __half2float(*(const half *)blk_b);
    const int8_t *qs = (const int8_t *)(blk_b + 2);
    for (int j = 0; j < 32; j++) {
      int idx = b * 32 + j;
      if (idx < ne)
        out[idx] = d * (float)qs[j];
    }
  }
}

// === Engine ===

class Engine {
public:
  float *d_x, *d_y, *d_emb, *d_nw, *d_src, *d_logits;
  float *d_norm_all;
  half *d_Kc, *d_Vc;
  uint8_t *d_emb_table, *d_out_table;
  uint8_t *d_layer_w, *h_staging;
  int max_layers_gpu;
  float *d_x_batch, *d_buf_q, *d_buf_k, *d_buf_v;
  int batch_capacity;
  size_t layer_w_size;
  bool graphs_built;
  bool all_preloaded;
  cudaGraphExec_t *exec_pre, *exec_post;
  cudaGraphExec_t *exec_pre2, *exec_post2;
  cudaStream_t gs_pre, gs_post;
  char *base;
  uint64_t ds;
  std::unordered_map<std::string, size_t> tsz;
  cudaStream_t s_copy;
  cudaEvent_t es, ep;
  cudaEvent_t ev_upload[2], ev_free[2];
  double tms;
  std::mt19937 rng;

  Engine(char *b, uint64_t d)
      : base(b), ds(d), tms(0), rng(std::random_device{}()), d_x_batch(nullptr),
        d_buf_q(nullptr), d_buf_k(nullptr), d_buf_v(nullptr), batch_capacity(0),
        exec_pre2(nullptr), exec_post2(nullptr), all_preloaded(false) {
    CUDA_CHECK(cudaMalloc(&d_x, g_FF * 4));
    CUDA_CHECK(cudaMalloc(&d_y, g_FF * 4));
    CUDA_CHECK(cudaMalloc(&d_emb, g_NE * 4));
    CUDA_CHECK(cudaMalloc(&d_nw, g_NE * 4));
    CUDA_CHECK(cudaMalloc(&d_src, g_FF * 4));
    CUDA_CHECK(
        cudaMalloc(&d_Kc, (size_t)g_num_layers * g_NK * g_MS * g_HD * 2));
    CUDA_CHECK(
        cudaMalloc(&d_Vc, (size_t)g_num_layers * g_NK * g_MS * g_HD * 2));
    CUDA_CHECK(cudaMalloc(&d_logits, g_VOC * 4));
    CUDA_CHECK(
        cudaMemset(d_Kc, 0, (size_t)g_num_layers * g_NK * g_MS * g_HD * 2));
    CUDA_CHECK(
        cudaMemset(d_Vc, 0, (size_t)g_num_layers * g_NK * g_MS * g_HD * 2));
    CUDA_CHECK(cudaMalloc(&d_norm_all, ((size_t)g_num_layers * 2 + 1) * g_NE *
                                           sizeof(float)));
    for (int l = 0; l < g_num_layers; l++) {
      char nbuf[64];
      sprintf(nbuf, "blk.%d.attn_norm.weight", l);
      if (tensors.find(nbuf) != tensors.end())
        CUDA_CHECK(cudaMemcpy(d_norm_all + (size_t)l * 2 * g_NE,
                              td<float>(nbuf), g_NE * sizeof(float),
                              cudaMemcpyHostToDevice));
      sprintf(nbuf, "blk.%d.ffn_norm.weight", l);
      if (tensors.find(nbuf) != tensors.end())
        CUDA_CHECK(cudaMemcpy(d_norm_all + (size_t)l * 2 * g_NE + g_NE,
                              td<float>(nbuf), g_NE * sizeof(float),
                              cudaMemcpyHostToDevice));
    }
    if (tensors.find("output_norm.weight") != tensors.end())
      CUDA_CHECK(cudaMemcpy(d_norm_all + (size_t)g_num_layers * 2 * g_NE,
                            td<float>("output_norm.weight"),
                            g_NE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventCreate(&es));
    CUDA_CHECK(cudaEventCreate(&ep));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_upload[0], cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_upload[1], cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_free[0], cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_free[1], cudaEventDisableTiming));
    CUDA_CHECK(cudaEventRecord(ev_free[0], 0));
    CUDA_CHECK(cudaEventRecord(ev_free[1], 0));
    CUDA_CHECK(cudaStreamCreateWithFlags(&s_copy, cudaStreamNonBlocking));

    for (auto &kv : tensors)
      tsz[kv.first] = tensor_gpu_size(kv.second);

    size_t max_layer = 0;
    for (int l = 0; l < g_num_layers; l++) {
      size_t ly = 0;
      char pf[16];
      sprintf(pf, "blk.%d.", l);
      for (auto &kv : tsz)
        if (kv.first.find(pf) == 0)
          ly += kv.second;
      if (ly > max_layer)
        max_layer = ly;
    }
    max_layer = (max_layer + 4095) & ~(size_t)4095;
    layer_w_size = max_layer;

    size_t emb_sz = tsz["token_embd.weight"];
    size_t out_sz = tsz["output.weight"];

    CUDA_CHECK(cudaMalloc(&d_emb_table, emb_sz));
    CUDA_CHECK(cudaMemcpy(d_emb_table, td<float>("token_embd.weight"), emb_sz,
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_out_table, out_sz));
    CUDA_CHECK(cudaMemcpy(d_out_table, td<uint8_t>("output.weight"), out_sz,
                          cudaMemcpyHostToDevice));

    size_t free_gpu, total_gpu;
    CUDA_CHECK(cudaMemGetInfo(&free_gpu, &total_gpu));
    size_t safety_margin = 512 * 1024 * 1024;
    max_layers_gpu =
        (int)((free_gpu > safety_margin ? free_gpu - safety_margin : 0) /
              max_layer);
    if (max_layers_gpu < 1)
      max_layers_gpu = 1;
    if (max_layers_gpu > g_num_layers)
      max_layers_gpu = g_num_layers;

    all_preloaded = (max_layers_gpu >= g_num_layers);
    fprintf(stderr,
            "[DIAG] max_layers_gpu=%d max_layer=%zu free_gpu=%.0fMB "
            "%s\n",
            max_layers_gpu, max_layer, free_gpu / 1048576.0,
            all_preloaded ? "(ALL PRELOADED)" : "");
    fflush(stderr);

    CUDA_CHECK(cudaHostAlloc(&h_staging, max_layer, cudaHostAllocDefault));
    CUDA_CHECK(cudaMalloc(&d_layer_w, (size_t)max_layers_gpu * max_layer));

    if (all_preloaded) {
      for (int l = 0; l < g_num_layers; l++) {
        upload_layer(l, d_layer_w + (size_t)l * max_layer);
      }
      if (!g_pipe) {
        printf("GPU: all %d layers preloaded (%.0fMB each), %dMB free → "
               "%dMB buf\n",
               g_num_layers, max_layer / 1e6, (int)(free_gpu / (1024 * 1024)),
               (int)((size_t)g_num_layers * max_layer / (1024 * 1024)));
      }
    } else if (!g_pipe) {
      size_t total_alloc = (size_t)max_layers_gpu * max_layer + emb_sz +
                           out_sz + g_FF * 4 * 3 + g_NE * 4 * 3 + g_VOC * 4 +
                           (size_t)g_num_layers * g_NK * g_MS * g_HD * 4 +
                           ((g_FF + 31) / 32) * 34 * 256;
      printf("GPU: %d layers/batch (%.0fMB each), %dMB free → %dMB buf, "
             "emb=%.0fMB, total=%.0fMB\n",
             max_layers_gpu, max_layer / 1e6, (int)(free_gpu / (1024 * 1024)),
             (int)(max_layers_gpu * max_layer / (1024 * 1024)), emb_sz / 1e6,
             total_alloc / 1e6);
    }
    build_graphs();
  }

  ~Engine() {
    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_emb);
    cudaFree(d_nw);
    cudaFree(d_src);
    cudaFree(d_Kc);
    cudaFree(d_Vc);
    cudaFree(d_norm_all);
    cudaFree(d_logits);
    cudaFree(d_emb_table);
    cudaFree(d_out_table);
    cudaFree(d_layer_w);
    cudaFreeHost(h_staging);
    if (d_x_batch)
      cudaFree(d_x_batch);
    if (d_buf_q)
      cudaFree(d_buf_q);
    if (d_buf_k)
      cudaFree(d_buf_k);
    if (d_buf_v)
      cudaFree(d_buf_v);
    if (graphs_built) {
      for (int l = 0; l < g_num_layers; l++) {
        if (!is_skip(l)) {
          if (exec_pre[l])
            cudaGraphExecDestroy(exec_pre[l]);
          if (exec_post[l])
            cudaGraphExecDestroy(exec_post[l]);
          if (!all_preloaded) {
            if (exec_pre2 && exec_pre2[l])
              cudaGraphExecDestroy(exec_pre2[l]);
            if (exec_post2 && exec_post2[l])
              cudaGraphExecDestroy(exec_post2[l]);
          }
        }
      }
      delete[] exec_pre;
      delete[] exec_post;
      if (!all_preloaded) {
        delete[] exec_pre2;
        delete[] exec_post2;
      }
      cudaStreamDestroy(gs_pre);
      cudaStreamDestroy(gs_post);
    }
    cudaEventDestroy(es);
    cudaEventDestroy(ep);
    cudaEventDestroy(ev_upload[0]);
    cudaEventDestroy(ev_upload[1]);
    cudaEventDestroy(ev_free[0]);
    cudaEventDestroy(ev_free[1]);
    cudaStreamDestroy(s_copy);
  }

  void reset() {
    CUDA_CHECK(
        cudaMemset(d_Kc, 0, (size_t)g_num_layers * g_NK * g_MS * g_HD * 2));
    CUDA_CHECK(
        cudaMemset(d_Vc, 0, (size_t)g_num_layers * g_NK * g_MS * g_HD * 2));
  }

  void ensure_batch_buf(int batch) {
    if (batch <= batch_capacity)
      return;
    if (d_x_batch) {
      cudaFree(d_x_batch);
      cudaFree(d_buf_q);
      cudaFree(d_buf_k);
      cudaFree(d_buf_v);
    }
    size_t sz = (size_t)batch * g_FF * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_x_batch, sz));
    CUDA_CHECK(cudaMalloc(&d_buf_q, sz));
    CUDA_CHECK(cudaMalloc(&d_buf_k, sz));
    CUDA_CHECK(cudaMalloc(&d_buf_v, sz));
    batch_capacity = batch;
  }

  template <typename T> T *td(const char *name) {
    auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : (T *)(base + ds + it->second.off);
  }

  void *tdv(const char *name) { return td<void>(name); }

  void upload_layer_async(int l, uint8_t *dst) {
    size_t off = 0;
    char n[64];
    int nkhd = g_NK * g_HD;

    sprintf(n, "blk.%d.attn_q.weight", l);
    size_t qsz = tsz[n];
    CUDA_CHECK(cudaMemcpyAsync(dst + off, td<void>(n), qsz,
                               cudaMemcpyHostToDevice, s_copy));
    off += qsz;
    if (tensors.find((sprintf(n, "blk.%d.attn_q.bias", l), n)) !=
        tensors.end()) {
      CUDA_CHECK(cudaMemcpyAsync(dst + off, td<void>(n), g_NE * 4,
                                 cudaMemcpyHostToDevice, s_copy));
      off += g_NE * 4;
    }

    sprintf(n, "blk.%d.attn_k.weight", l);
    size_t ksz = tsz[n];
    CUDA_CHECK(cudaMemcpyAsync(dst + off, td<void>(n), ksz,
                               cudaMemcpyHostToDevice, s_copy));
    off += ksz;
    if (tensors.find((sprintf(n, "blk.%d.attn_k.bias", l), n)) !=
        tensors.end()) {
      CUDA_CHECK(cudaMemcpyAsync(dst + off, td<void>(n), nkhd * 4,
                                 cudaMemcpyHostToDevice, s_copy));
      off += nkhd * 4;
    }

    sprintf(n, "blk.%d.attn_v.weight", l);
    size_t vsz = tsz[n];
    CUDA_CHECK(cudaMemcpyAsync(dst + off, td<void>(n), vsz,
                               cudaMemcpyHostToDevice, s_copy));
    off += vsz;
    if (tensors.find((sprintf(n, "blk.%d.attn_v.bias", l), n)) !=
        tensors.end()) {
      CUDA_CHECK(cudaMemcpyAsync(dst + off, td<void>(n), nkhd * 4,
                                 cudaMemcpyHostToDevice, s_copy));
      off += nkhd * 4;
    }

    sprintf(n, "blk.%d.attn_output.weight", l);
    size_t osz = tsz[n];
    CUDA_CHECK(cudaMemcpyAsync(dst + off, td<void>(n), osz,
                               cudaMemcpyHostToDevice, s_copy));
    off += osz;

    sprintf(n, "blk.%d.ffn_gate.weight", l);
    size_t gsz = tsz[n];
    CUDA_CHECK(cudaMemcpyAsync(dst + off, td<void>(n), gsz,
                               cudaMemcpyHostToDevice, s_copy));
    off += gsz;

    sprintf(n, "blk.%d.ffn_up.weight", l);
    size_t usz = tsz[n];
    CUDA_CHECK(cudaMemcpyAsync(dst + off, td<void>(n), usz,
                               cudaMemcpyHostToDevice, s_copy));
    off += usz;

    sprintf(n, "blk.%d.ffn_down.weight", l);
    size_t dsz = tsz[n];
    CUDA_CHECK(cudaMemcpyAsync(dst + off, td<void>(n), dsz,
                               cudaMemcpyHostToDevice, s_copy));
    off += dsz;
  }

  void upload_layer(int l, uint8_t *dst) {
    size_t off = 0;
    char n[64];
    int nkhd = g_NK * g_HD;

    sprintf(n, "blk.%d.attn_q.weight", l);
    size_t qsz = tsz[n];
    CUDA_CHECK(cudaMemcpy(dst + off, td<void>(n), qsz, cudaMemcpyHostToDevice));
    off += qsz;
    if (tensors.find((sprintf(n, "blk.%d.attn_q.bias", l), n)) !=
        tensors.end()) {
      CUDA_CHECK(
          cudaMemcpy(dst + off, td<void>(n), g_NE * 4, cudaMemcpyHostToDevice));
      off += g_NE * 4;
    }

    sprintf(n, "blk.%d.attn_k.weight", l);
    size_t ksz = tsz[n];
    CUDA_CHECK(cudaMemcpy(dst + off, td<void>(n), ksz, cudaMemcpyHostToDevice));
    off += ksz;
    if (tensors.find((sprintf(n, "blk.%d.attn_k.bias", l), n)) !=
        tensors.end()) {
      CUDA_CHECK(
          cudaMemcpy(dst + off, td<void>(n), nkhd * 4, cudaMemcpyHostToDevice));
      off += nkhd * 4;
    }

    sprintf(n, "blk.%d.attn_v.weight", l);
    size_t vsz = tsz[n];
    CUDA_CHECK(cudaMemcpy(dst + off, td<void>(n), vsz, cudaMemcpyHostToDevice));
    off += vsz;
    if (tensors.find((sprintf(n, "blk.%d.attn_v.bias", l), n)) !=
        tensors.end()) {
      CUDA_CHECK(
          cudaMemcpy(dst + off, td<void>(n), nkhd * 4, cudaMemcpyHostToDevice));
      off += nkhd * 4;
    }

    sprintf(n, "blk.%d.attn_output.weight", l);
    size_t osz = tsz[n];
    CUDA_CHECK(cudaMemcpy(dst + off, td<void>(n), osz, cudaMemcpyHostToDevice));
    off += osz;

    sprintf(n, "blk.%d.ffn_gate.weight", l);
    size_t gsz = tsz[n];
    CUDA_CHECK(cudaMemcpy(dst + off, td<void>(n), gsz, cudaMemcpyHostToDevice));
    off += gsz;

    sprintf(n, "blk.%d.ffn_up.weight", l);
    size_t usz = tsz[n];
    CUDA_CHECK(cudaMemcpy(dst + off, td<void>(n), usz, cudaMemcpyHostToDevice));
    off += usz;

    sprintf(n, "blk.%d.ffn_down.weight", l);
    size_t dsz = tsz[n];
    CUDA_CHECK(cudaMemcpy(dst + off, td<void>(n), dsz, cudaMemcpyHostToDevice));
    off += dsz;
  }

  void record_one_layer(int l, uint8_t *wbuf, cudaGraphExec_t *out_pre,
                        cudaGraphExec_t *out_post) {
    int nkhd = g_NK * g_HD;
    char n[64];

    size_t off = 0;
    uint8_t *wq = wbuf + off;
    size_t qsz = tsz[(sprintf(n, "blk.%d.attn_q.weight", l), n)];
    off += qsz;
    bool has_qb =
        tensors.find((sprintf(n, "blk.%d.attn_q.bias", l), n)) != tensors.end();
    if (has_qb)
      off += g_NE * 4;

    uint8_t *wk = wbuf + off;
    size_t ksz = tsz[(sprintf(n, "blk.%d.attn_k.weight", l), n)];
    off += ksz;
    bool has_kb =
        tensors.find((sprintf(n, "blk.%d.attn_k.bias", l), n)) != tensors.end();
    if (has_kb)
      off += nkhd * 4;

    uint8_t *wv = wbuf + off;
    size_t vsz = tsz[(sprintf(n, "blk.%d.attn_v.weight", l), n)];
    off += vsz;
    bool has_vb =
        tensors.find((sprintf(n, "blk.%d.attn_v.bias", l), n)) != tensors.end();
    if (has_vb)
      off += nkhd * 4;

    uint8_t *wo = wbuf + off;
    size_t osz = tsz[(sprintf(n, "blk.%d.attn_output.weight", l), n)];
    off += osz;

    uint8_t *wg = wbuf + off;
    size_t gsz = tsz[(sprintf(n, "blk.%d.ffn_gate.weight", l), n)];
    off += gsz;

    uint8_t *wu = wbuf + off;
    size_t usz = tsz[(sprintf(n, "blk.%d.ffn_up.weight", l), n)];
    off += usz;

    uint8_t *wd = wbuf + off;
    int type_q = tensors[(sprintf(n, "blk.%d.attn_q.weight", l), n)].type;
    int type_k = tensors[(sprintf(n, "blk.%d.attn_k.weight", l), n)].type;
    int type_v = tensors[(sprintf(n, "blk.%d.attn_v.weight", l), n)].type;
    int type_o = tensors[(sprintf(n, "blk.%d.attn_output.weight", l), n)].type;
    int type_g = tensors[(sprintf(n, "blk.%d.ffn_gate.weight", l), n)].type;
    int type_u = tensors[(sprintf(n, "blk.%d.ffn_up.weight", l), n)].type;
    int type_d = tensors[(sprintf(n, "blk.%d.ffn_down.weight", l), n)].type;

    const float *attn_nw = d_norm_all + (size_t)l * 2 * g_NE;
    const float *ffn_nw = d_norm_all + (size_t)l * 2 * g_NE + g_NE;

    /* ===== PRE-ATTN GRAPH ===== */
    cudaStreamBeginCapture(gs_pre, cudaStreamCaptureModeGlobal);
    {
      rmsnorm(attn_nw);
      cudaMemcpyAsync(d_x, d_y, g_NE * 4, cudaMemcpyDeviceToDevice, 0);
      bool use_fused_qk = (type_q == 12 && type_k == 12 && !has_qb && !has_kb);
      if (use_fused_qk) {
        int blocks = (g_NE + 255) / 256;
        size_t smem = 256 * 4 + 256 + 32 + (size_t)g_NE * 4 + (size_t)nkhd * 4;
        gemv_qk_rope_q4k_dp4a_fused<<<blocks, 256, smem>>>(
            d_y, wq, wk, d_y, d_y + (size_t)g_NH * g_HD, g_NE, nkhd, g_NE, g_NH,
            g_NK, g_HD, g_THETA);
      } else {
        gemv_q(g_NE, g_NE, d_y, wq, type_q);
        if (has_qb)
          add_k<<<(g_NE + 255) / 256, 256>>>(d_y, (const float *)(wbuf + qsz),
                                             g_NE);
        gemv_q(nkhd, g_NE, d_y + g_NH * g_HD, wk, type_k);
        if (has_kb)
          add_k<<<(nkhd + 255) / 256, 256>>>(
              d_y + g_NH * g_HD,
              (const float *)(wbuf + qsz + (has_qb ? g_NE * 4 : 0) + ksz),
              nkhd);
        rope(g_NH, g_NK);
      }
      gemv_q(nkhd, g_NE, d_y + g_NH * g_HD + nkhd, wv, type_v);
      if (has_vb) {
        size_t vb_off =
            qsz + (has_qb ? g_NE * 4 : 0) + ksz + (has_kb ? nkhd * 4 : 0) + vsz;
        add_k<<<(nkhd + 255) / 256, 256>>>(
            d_y + g_NH * g_HD + nkhd, (const float *)(wbuf + vb_off), nkhd);
      }
    }
    cudaGraph_t g_pre;
    CUDA_CHECK(cudaStreamEndCapture(gs_pre, &g_pre));
    CUDA_CHECK(cudaGraphInstantiate(out_pre, g_pre, NULL, NULL, 0));
    CUDA_CHECK(cudaGraphDestroy(g_pre));

    /* ===== POST-ATTN GRAPH ===== */
    cudaStreamBeginCapture(gs_post, cudaStreamCaptureModeGlobal);
    {
      cudaMemcpyAsync(d_x, d_src, g_NE * 4, cudaMemcpyDeviceToDevice, 0);
      gemv_q(g_NE, g_NE, d_y, wo, type_o);
      add_k<<<(g_NE + 255) / 256, 256>>>(d_emb, d_y, g_NE);
      rmsnorm(ffn_nw);
      cudaMemcpyAsync(d_x, d_y, g_NE * 4, cudaMemcpyDeviceToDevice, 0);
      gemv_q(g_FF, g_NE, d_src, wg, type_g);
      gemv_q(g_FF, g_NE, d_y, wu, type_u);
      silu_mul_k<<<(g_FF + 255) / 256, 256>>>(d_src, d_y, g_FF);
      cudaMemcpyAsync(d_x, d_src, g_FF * 4, cudaMemcpyDeviceToDevice, 0);
      gemv_q(g_NE, g_FF, d_y, wd, type_d);
      add_k<<<(g_NE + 255) / 256, 256>>>(d_emb, d_y, g_NE);
    }
    cudaGraph_t g_post;
    CUDA_CHECK(cudaStreamEndCapture(gs_post, &g_post));
    CUDA_CHECK(cudaGraphInstantiate(out_post, g_post, NULL, NULL, 0));
    CUDA_CHECK(cudaGraphDestroy(g_post));
  }

  void build_graphs() {
    exec_pre = new cudaGraphExec_t[g_num_layers]();
    exec_post = new cudaGraphExec_t[g_num_layers]();
    cudaStreamCreate(&gs_pre);
    cudaStreamCreate(&gs_post);

    if (all_preloaded) {
      for (int l = 0; l < g_num_layers; l++) {
        if (is_skip(l))
          continue;
        uint8_t *wbuf = d_layer_w + (size_t)l * layer_w_size;
        record_one_layer(l, wbuf, &exec_pre[l], &exec_post[l]);
      }
    } else {
      exec_pre2 = new cudaGraphExec_t[g_num_layers]();
      exec_post2 = new cudaGraphExec_t[g_num_layers]();
      for (int l = 0; l < g_num_layers; l++) {
        if (is_skip(l))
          continue;
        upload_layer(l, d_layer_w);
        record_one_layer(l, d_layer_w, &exec_pre[l], &exec_post[l]);
        upload_layer(l, d_layer_w + layer_w_size);
        record_one_layer(l, d_layer_w + layer_w_size, &exec_pre2[l],
                         &exec_post2[l]);
      }
    }

    CUDA_CHECK(cudaStreamSynchronize(gs_pre));
    CUDA_CHECK(cudaStreamSynchronize(gs_post));
    graphs_built = true;

    fprintf(stderr, "[CUDA Graph] Built %s graphs for %d layers (%.1fMB)\n",
            all_preloaded ? "preloaded" : "2x pre+post", g_num_layers - g_nskip,
            layer_w_size / 1e6);
    fflush(stderr);
  }

  void rmsnorm(const float *w, float eps = 1e-6f) {
    rmsnorm_k<<<1, 256>>>(d_y, d_emb, w, g_NE, eps);
    CUDA_CHECK(cudaGetLastError());
  }

  void rope(int nq, int nk) {
    rope_k<<<1, g_HD / 2>>>(d_y, d_y + g_NH * g_HD, nq, nk, g_HD, g_THETA);
    CUDA_CHECK(cudaGetLastError());
  }

  void attn(int l, int p) {
    int g = g_NH / g_NK, smem = ((p + 1) * 4 + 255) & ~255;
    attn_k<<<g_NH, min(g_HD, 256), smem>>>(
        d_src, d_y, d_Kc + (size_t)l * g_NK * g_MS * g_HD,
        d_Vc + (size_t)l * g_NK * g_MS * g_HD, p, g, g_HD, g_NK);
    CUDA_CHECK(cudaGetLastError());
  }

  void svkv(int l, int p) {
    int k_size = g_NK * g_HD;
    fp32_to_fp16_k<<<(k_size + 255) / 256, 256>>>(
        d_y + g_NH * g_HD,
        d_Kc + (size_t)l * g_NK * g_MS * g_HD + (size_t)p * g_NK * g_HD,
        k_size);
    CUDA_CHECK(cudaGetLastError());
    fp32_to_fp16_k<<<(k_size + 255) / 256, 256>>>(
        d_y + g_NH * g_HD + g_NK * g_HD,
        d_Vc + (size_t)l * g_NK * g_MS * g_HD + (size_t)p * g_NK * g_HD,
        k_size);
    CUDA_CHECK(cudaGetLastError());
  }

  void gemv_q(int N, int K, float *y, const uint8_t *w, int type, int batch = 1,
              int out_stride = -1, int input_stride = -1) {
    if (out_stride < 0)
      out_stride = N;
    if (input_stride < 0)
      input_stride = K;
    int thr = 256, blk_n = (N + 255) / 256;
#ifdef USE_DP4A
    if (type == 12 || type == 14 || type == 6) {
      dim3 grid_gemv(blk_n, batch);
      size_t smem_size = 256 * sizeof(float) + 256 + 256;
      if (type == 12)
        gemv_q4k_dp4a_fused_batch<<<grid_gemv, thr, smem_size>>>(
            d_x, w, y, N, K, batch, input_stride, out_stride);
      else if (type == 14)
        gemv_q6k_dp4a_fused_batch<<<grid_gemv, thr, smem_size>>>(
            d_x, w, y, N, K, batch, input_stride, out_stride);
      else
        gemv_q5k_dp4a_fused_batch<<<grid_gemv, thr, 256>>>(
            d_x, w, y, N, K, batch, input_stride, out_stride);
    } else {
      dim3 grid(blk_n, batch);
      int smem = thr * sizeof(float);
      if (type == 8)
        gemv_q8k_k<<<grid, thr, smem>>>(d_x, w, y, N, K, batch, out_stride,
                                        input_stride);
      else
        gemv_k_batch<<<grid, thr>>>(d_x, (const float *)w, y, N, K, batch,
                                    out_stride, input_stride);
    }
#else
    dim3 grid(blk_n, batch);
    int smem = thr * sizeof(float);
    if (type == 12)
      gemv_q4k_k<<<grid, thr, smem>>>(d_x, w, y, N, K, batch, out_stride,
                                      input_stride);
    else if (type == 14)
      gemv_q6k_k<<<grid, thr, smem>>>(d_x, w, y, N, K, batch, out_stride,
                                      input_stride);
    else if (type == 6)
      gemv_q5k_k<<<grid, thr, smem>>>(d_x, w, y, N, K, batch, out_stride,
                                      input_stride);
    else if (type == 8)
      gemv_q8k_k<<<grid, thr, smem>>>(d_x, w, y, N, K, batch, out_stride,
                                      input_stride);
    else
      gemv_k_batch<<<grid, thr>>>(d_x, (const float *)w, y, N, K, batch,
                                  out_stride, input_stride);
#endif
    CUDA_CHECK(cudaGetLastError());
  }

  void layer_compute(int l, int p, uint8_t *wbuf) {
    char n[64];
    int nkhd = g_NK * g_HD;
    size_t off = 0;

    const float *attn_nw = d_norm_all + (size_t)l * 2 * g_NE;
    const float *ffn_nw = d_norm_all + (size_t)l * 2 * g_NE + g_NE;
    rmsnorm(attn_nw);

    uint8_t *wq = wbuf + off;
    size_t qsz = tsz[(sprintf(n, "blk.%d.attn_q.weight", l), n)];
    off += qsz;
    CUDA_CHECK(cudaMemcpy(d_x, d_y, g_NE * 4, cudaMemcpyDeviceToDevice));
    gemv_q(g_NE, g_NE, d_y, wq,
           tensors[(sprintf(n, "blk.%d.attn_q.weight", l), n)].type);
    if (tensors.find((sprintf(n, "blk.%d.attn_q.bias", l), n)) !=
        tensors.end()) {
      add_k<<<(g_NE + 255) / 256, 256>>>(d_y, (const float *)(wbuf + off),
                                         g_NE);
      CUDA_CHECK(cudaGetLastError());
      off += g_NE * 4;
    }

    uint8_t *wk = wbuf + off;
    size_t ksz = tsz[(sprintf(n, "blk.%d.attn_k.weight", l), n)];
    off += ksz;
    gemv_q(nkhd, g_NE, d_y + g_NH * g_HD, wk,
           tensors[(sprintf(n, "blk.%d.attn_k.weight", l), n)].type);
    if (tensors.find((sprintf(n, "blk.%d.attn_k.bias", l), n)) !=
        tensors.end()) {
      add_k<<<(nkhd + 255) / 256, 256>>>(d_y + g_NH * g_HD,
                                         (const float *)(wbuf + off), nkhd);
      CUDA_CHECK(cudaGetLastError());
      off += nkhd * 4;
    }

    uint8_t *wv = wbuf + off;
    size_t vsz = tsz[(sprintf(n, "blk.%d.attn_v.weight", l), n)];
    off += vsz;
    gemv_q(nkhd, g_NE, d_y + g_NH * g_HD + nkhd, wv,
           tensors[(sprintf(n, "blk.%d.attn_v.weight", l), n)].type);
    if (tensors.find((sprintf(n, "blk.%d.attn_v.bias", l), n)) !=
        tensors.end()) {
      add_k<<<(nkhd + 255) / 256, 256>>>(d_y + g_NH * g_HD + nkhd,
                                         (const float *)(wbuf + off), nkhd);
      CUDA_CHECK(cudaGetLastError());
      off += nkhd * 4;
    }

    rope(g_NH, g_NK);
    svkv(l, p);
    attn(l, p);

    uint8_t *wo = wbuf + off;
    size_t osz = tsz[(sprintf(n, "blk.%d.attn_output.weight", l), n)];
    off += osz;
    CUDA_CHECK(cudaMemcpy(d_x, d_src, g_NE * 4, cudaMemcpyDeviceToDevice));
    gemv_q(g_NE, g_NE, d_y, wo,
           tensors[(sprintf(n, "blk.%d.attn_output.weight", l), n)].type);

    add_k<<<(g_NE + 255) / 256, 256>>>(d_emb, d_y, g_NE);
    CUDA_CHECK(cudaGetLastError());

    rmsnorm(ffn_nw);

    uint8_t *wg = wbuf + off;
    size_t gsz = tsz[(sprintf(n, "blk.%d.ffn_gate.weight", l), n)];
    off += gsz;
    CUDA_CHECK(cudaMemcpy(d_x, d_y, g_NE * 4, cudaMemcpyDeviceToDevice));
    gemv_q(g_FF, g_NE, d_src, wg,
           tensors[(sprintf(n, "blk.%d.ffn_gate.weight", l), n)].type);

    uint8_t *wu = wbuf + off;
    size_t usz = tsz[(sprintf(n, "blk.%d.ffn_up.weight", l), n)];
    off += usz;
    gemv_q(g_FF, g_NE, d_y, wu,
           tensors[(sprintf(n, "blk.%d.ffn_up.weight", l), n)].type);

    silu_mul_k<<<(g_FF + 255) / 256, 256>>>(d_src, d_y, g_FF);
    CUDA_CHECK(cudaGetLastError());

    uint8_t *wd = wbuf + off;
    CUDA_CHECK(cudaMemcpy(d_x, d_src, g_FF * 4, cudaMemcpyDeviceToDevice));
    gemv_q(g_NE, g_FF, d_y, wd,
           tensors[(sprintf(n, "blk.%d.ffn_down.weight", l), n)].type);

    add_k<<<(g_NE + 255) / 256, 256>>>(d_emb, d_y, g_NE);
  }

  double layer(int l, int p) {
    cudaEventRecord(es);

    int li = 0;
    while (li < g_num_layers) {
      while (li < g_num_layers && is_skip(li))
        li++;
      if (li >= g_num_layers)
        break;

      int batch_start = li, batch_used = 0;
      while (li < g_num_layers && batch_used < max_layers_gpu) {
        if (!is_skip(li)) {
          upload_layer(li, d_layer_w + (size_t)batch_used * layer_w_size);
          batch_used++;
        }
        li++;
      }

      li = batch_start;
      int batch_idx = 0;
      while (li < g_num_layers && batch_idx < batch_used) {
        if (!is_skip(li)) {
          layer_compute(li, p, d_layer_w + (size_t)batch_idx * layer_w_size);
          batch_idx++;
        }
        li++;
      }
    }

    cudaEventRecord(ep);
    cudaEventSynchronize(ep);
    float ms;
    cudaEventElapsedTime(&ms, es, ep);
    tms += ms;
    return ms;
  }

  void reset_timer() { tms = 0; }

  void embed(int tid) {
    auto it = tensors.find("token_embd.weight");
    if (it == tensors.end())
      return;

    int type = it->second.type;

    if (type == 12)
      embed_q4k_k<<<64, 256>>>(d_emb_table, tid, d_emb, g_NE);
    else if (type == 14)
      embed_q6k_k<<<64, 256>>>(d_emb_table, tid, d_emb, g_NE);
    else if (type == 6)
      embed_q5k_k<<<64, 256>>>(d_emb_table, tid, d_emb, g_NE);
    else if (type == 8)
      embed_q8k_k<<<64, 256>>>(d_emb_table, tid, d_emb, g_NE);
    CUDA_CHECK(cudaGetLastError());
  }

  void lm_head(float temp = 1.0f, int top_k = 40, float top_p = 0.9f) {
    auto it = tensors.find("output.weight");
    if (it == tensors.end())
      return;

    auto itn = tensors.find("output_norm.weight");
    if (itn != tensors.end()) {
      rmsnorm(d_norm_all + (size_t)g_num_layers * 2 * g_NE);
      CUDA_CHECK(cudaMemcpy(d_x, d_y, g_NE * 4, cudaMemcpyDeviceToDevice));
    } else {
      CUDA_CHECK(cudaMemcpy(d_x, d_emb, g_NE * 4, cudaMemcpyDeviceToDevice));
    }

    int type = it->second.type;
    gemv_q(g_VOC, g_NE, d_logits, d_out_table, type);
  }

  int sample(float temp = 1.0f, int top_k = 40, float top_p = 0.9f) {
    float *logits = new float[g_VOC];
    CUDA_CHECK(cudaMemcpy(logits, d_logits, g_VOC * 4, cudaMemcpyDeviceToHost));

    for (int i = 151643; i <= 151664; i++)
      if (i < g_VOC)
        logits[i] = -1e10f;
    for (int i = 151665; i < g_VOC; i++)
      logits[i] = -1e10f;

    float max_val = logits[0];
    for (int i = 1; i < g_VOC; i++)
      if (logits[i] > max_val)
        max_val = logits[i];

    float sum = 0;
    for (int i = 0; i < g_VOC; i++) {
      logits[i] = expf((logits[i] - max_val) / temp);
      sum += logits[i];
    }

    std::vector<std::pair<float, int>> indexed;
    for (int i = 0; i < g_VOC; i++) {
      logits[i] /= sum;
      indexed.push_back({logits[i], i});
    }
    std::sort(indexed.begin(), indexed.end(),
              std::greater<std::pair<float, int>>());
    float cumsum = 0;
    int k = std::min(top_k, g_VOC);
    std::vector<std::pair<float, int>> topk;
    for (int i = 0; i < k; i++) {
      cumsum += indexed[i].first;
      topk.push_back(indexed[i]);
      if (cumsum >= top_p)
        break;
    }
    std::uniform_real_distribution<float> dist(0.0f, cumsum);
    float r = dist(rng);
    cumsum = 0;
    for (auto &p : topk) {
      cumsum += p.first;
      if (r <= cumsum) {
        delete[] logits;
        return p.second;
      }
    }
    delete[] logits;
    return topk.back().second;
  }

  void forward_batch_prefill(int *tokens, int n_tokens) {
    if (n_tokens <= 0)
      return;

    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEventRecord(es);

    ensure_batch_buf(n_tokens);

    float *d_emb_batch;
    CUDA_CHECK(
        cudaMalloc(&d_emb_batch, (size_t)n_tokens * g_NE * sizeof(float)));

    for (int i = 0; i < n_tokens; i++) {
      embed(tokens[i]);
      CUDA_CHECK(cudaMemcpy(d_emb_batch + (size_t)i * g_NE, d_emb,
                            g_NE * sizeof(float), cudaMemcpyDeviceToDevice));
    }

    int first_real = 0;
    while (first_real < g_num_layers && is_skip(first_real))
      first_real++;
    if (first_real >= g_num_layers) {
      cudaFree(d_emb_batch);
      return;
    }

    upload_layer_async(first_real, d_layer_w);
    CUDA_CHECK(cudaEventRecord(ev_upload[0], s_copy));

    float *saved_d_x = d_x;
    d_x = d_x_batch;
    dim3 grid_res((g_NE + 255) / 256, n_tokens);

    int cur_buf = 0;
    for (int l = 0; l < g_num_layers; l++) {
      if (is_skip(l))
        continue;

      int nxt_buf = 1 - cur_buf;
      int next_l = l + 1;
      while (next_l < g_num_layers && is_skip(next_l))
        next_l++;
      if (next_l < g_num_layers) {
        CUDA_CHECK(cudaStreamWaitEvent(s_copy, ev_free[nxt_buf]));
        upload_layer_async(next_l, d_layer_w + (nxt_buf ? layer_w_size : 0));
        CUDA_CHECK(cudaEventRecord(ev_upload[nxt_buf], s_copy));
      }

      CUDA_CHECK(cudaStreamWaitEvent(0, ev_upload[cur_buf]));

      uint8_t *wbuf = d_layer_w + (cur_buf ? layer_w_size : 0);
      char n[64];
      int nkhd = g_NK * g_HD;
      size_t off = 0;

      auto itn_an = tensors.find((sprintf(n, "blk.%d.attn_norm.weight", l), n));
      const float *attn_nw_prefill = d_norm_all + (size_t)l * 2 * g_NE;
      for (int t = 0; t < n_tokens; t++) {
        CUDA_CHECK(cudaMemcpy(d_emb, d_emb_batch + (size_t)t * g_NE, g_NE * 4,
                              cudaMemcpyDeviceToDevice));
        rmsnorm(attn_nw_prefill);
        CUDA_CHECK(cudaMemcpy(d_x_batch + (size_t)t * g_FF, d_y, g_NE * 4,
                              cudaMemcpyDeviceToDevice));
      }

      uint8_t *wq = wbuf + off;
      size_t qsz = tsz[(sprintf(n, "blk.%d.attn_q.weight", l), n)];
      off += qsz;
      int type_q = tensors[(sprintf(n, "blk.%d.attn_q.weight", l), n)].type;
      gemv_q(g_NE, g_NE, d_buf_q, wq, type_q, n_tokens, g_FF, g_FF);
      if (tensors.find((sprintf(n, "blk.%d.attn_q.bias", l), n)) !=
          tensors.end()) {
        dim3 gb((g_NE + 255) / 256, n_tokens);
        add_k_batch<<<gb, 256>>>(d_buf_q, (const float *)(wbuf + off), g_NE,
                                 n_tokens, g_FF);
        CUDA_CHECK(cudaGetLastError());
        off += g_NE * 4;
      }

      uint8_t *wk = wbuf + off;
      size_t ksz = tsz[(sprintf(n, "blk.%d.attn_k.weight", l), n)];
      off += ksz;
      int type_k = tensors[(sprintf(n, "blk.%d.attn_k.weight", l), n)].type;
      gemv_q(nkhd, g_NE, d_buf_k, wk, type_k, n_tokens, g_FF, g_FF);
      if (tensors.find((sprintf(n, "blk.%d.attn_k.bias", l), n)) !=
          tensors.end()) {
        dim3 gb((nkhd + 255) / 256, n_tokens);
        add_k_batch<<<gb, 256>>>(d_buf_k, (const float *)(wbuf + off), nkhd,
                                 n_tokens, g_FF);
        CUDA_CHECK(cudaGetLastError());
        off += nkhd * 4;
      }

      uint8_t *wv = wbuf + off;
      size_t vsz = tsz[(sprintf(n, "blk.%d.attn_v.weight", l), n)];
      off += vsz;
      int type_v = tensors[(sprintf(n, "blk.%d.attn_v.weight", l), n)].type;
      gemv_q(nkhd, g_NE, d_buf_v, wv, type_v, n_tokens, g_FF, g_FF);
      if (tensors.find((sprintf(n, "blk.%d.attn_v.bias", l), n)) !=
          tensors.end()) {
        dim3 gb((nkhd + 255) / 256, n_tokens);
        add_k_batch<<<gb, 256>>>(d_buf_v, (const float *)(wbuf + off), nkhd,
                                 n_tokens, g_FF);
        CUDA_CHECK(cudaGetLastError());
        off += nkhd * 4;
      }

      for (int t = 0; t < n_tokens; t++) {
        CUDA_CHECK(cudaMemcpy(d_y, d_buf_q + (size_t)t * g_FF, g_NE * 4,
                              cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_y + g_NH * g_HD, d_buf_k + (size_t)t * g_FF,
                              nkhd * 4, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_y + g_NH * g_HD + nkhd,
                              d_buf_v + (size_t)t * g_FF, nkhd * 4,
                              cudaMemcpyDeviceToDevice));

        cudaMemcpyToSymbol(g_dev_pos, &t, sizeof(int), 0,
                           cudaMemcpyHostToDevice);
        rope(g_NH, g_NK);
        svkv(l, t);
        attn(l, t);

        CUDA_CHECK(cudaMemcpy(d_buf_v + (size_t)t * g_FF, d_src, g_NE * 4,
                              cudaMemcpyDeviceToDevice));
      }

      for (int t = 0; t < n_tokens; t++) {
        CUDA_CHECK(
            cudaMemcpy(d_x_batch + (size_t)t * g_FF, d_buf_v + (size_t)t * g_FF,
                       (size_t)g_NE * sizeof(float), cudaMemcpyDeviceToDevice));
      }
      uint8_t *wo = wbuf + off;
      size_t osz = tsz[(sprintf(n, "blk.%d.attn_output.weight", l), n)];
      off += osz;
      int type_o =
          tensors[(sprintf(n, "blk.%d.attn_output.weight", l), n)].type;
      gemv_q(g_NE, g_NE, d_buf_q, wo, type_o, n_tokens, g_FF, g_FF);

      add_residual_batch_k<<<grid_res, 256>>>(d_emb_batch, d_buf_q, g_NE,
                                              n_tokens, g_NE, g_FF);
      CUDA_CHECK(cudaGetLastError());

      {
        float tmp[4];
        CUDA_CHECK(cudaMemcpy(tmp, d_emb_batch, 4 * sizeof(float),
                              cudaMemcpyDeviceToHost));
        if (isnan((double)tmp[0])) {
          fprintf(stderr, "NaN at layer %d\n", l);
          fflush(stderr);
        }
      }

      auto itn_fn = tensors.find((sprintf(n, "blk.%d.ffn_norm.weight", l), n));
      const float *ffn_nw_prefill = d_norm_all + (size_t)l * 2 * g_NE + g_NE;
      for (int t = 0; t < n_tokens; t++) {
        CUDA_CHECK(cudaMemcpy(d_emb, d_emb_batch + (size_t)t * g_NE, g_NE * 4,
                              cudaMemcpyDeviceToDevice));
        rmsnorm(ffn_nw_prefill);
        CUDA_CHECK(cudaMemcpy(d_x_batch + (size_t)t * g_FF, d_y, g_NE * 4,
                              cudaMemcpyDeviceToDevice));
      }

      uint8_t *wg = wbuf + off;
      size_t gsz = tsz[(sprintf(n, "blk.%d.ffn_gate.weight", l), n)];
      off += gsz;
      int type_g = tensors[(sprintf(n, "blk.%d.ffn_gate.weight", l), n)].type;
      gemv_q(g_FF, g_NE, d_buf_k, wg, type_g, n_tokens, g_FF, g_FF);

      uint8_t *wu = wbuf + off;
      size_t usz = tsz[(sprintf(n, "blk.%d.ffn_up.weight", l), n)];
      off += usz;
      int type_u = tensors[(sprintf(n, "blk.%d.ffn_up.weight", l), n)].type;
      gemv_q(g_FF, g_NE, d_buf_v, wu, type_u, n_tokens, g_FF, g_FF);

      dim3 grid_silu((g_FF + 255) / 256, n_tokens);
      silu_mul_batch_k<<<grid_silu, 256>>>(d_buf_k, d_buf_v, g_FF, n_tokens,
                                           g_FF);
      CUDA_CHECK(cudaGetLastError());

      CUDA_CHECK(cudaMemcpy(d_x_batch, d_buf_k, (size_t)n_tokens * g_FF * 4,
                            cudaMemcpyDeviceToDevice));
      uint8_t *wd = wbuf + off;
      int type_d = tensors[(sprintf(n, "blk.%d.ffn_down.weight", l), n)].type;
      gemv_q(g_NE, g_FF, d_buf_q, wd, type_d, n_tokens, g_FF, g_FF);

      add_residual_batch_k<<<grid_res, 256>>>(d_emb_batch, d_buf_q, g_NE,
                                              n_tokens, g_NE, g_FF);
      CUDA_CHECK(cudaGetLastError());

      CUDA_CHECK(cudaEventRecord(ev_free[cur_buf], 0));

      cur_buf = nxt_buf;
    }

    d_x = saved_d_x;

    CUDA_CHECK(cudaMemcpy(d_emb, d_emb_batch + (size_t)(n_tokens - 1) * g_NE,
                          g_NE * sizeof(float), cudaMemcpyDeviceToDevice));

    cudaFree(d_emb_batch);

    cudaEventRecord(ep);
    cudaEventSynchronize(ep);
    float ms;
    cudaEventElapsedTime(&ms, es, ep);
    tms += ms;
  }

  void forward_single(int token, int pos) {
    cudaEventRecord(es);
    embed(token);

    cudaMemcpyToSymbol(g_dev_pos, &pos, sizeof(int), 0, cudaMemcpyHostToDevice);

    if (all_preloaded) {
      for (int l = 0; l < g_num_layers; l++) {
        if (is_skip(l))
          continue;
        cudaGraphLaunch(exec_pre[l], 0);
        svkv(l, pos);
        attn(l, pos);
        cudaGraphLaunch(exec_post[l], 0);
      }
    } else {
      int cur = 0;
      int first = 0;
      while (first < g_num_layers && is_skip(first))
        first++;
      if (first >= g_num_layers)
        return;

      upload_layer_async(first, d_layer_w);
      CUDA_CHECK(cudaEventRecord(ev_upload[0], s_copy));

      for (int l = first; l < g_num_layers; l++) {
        if (is_skip(l))
          continue;

        CUDA_CHECK(cudaStreamWaitEvent(0, ev_upload[cur]));

        (cur == 0) ? cudaGraphLaunch(exec_pre[l], 0)
                   : cudaGraphLaunch(exec_pre2[l], 0);
        svkv(l, pos);
        attn(l, pos);
        (cur == 0) ? cudaGraphLaunch(exec_post[l], 0)
                   : cudaGraphLaunch(exec_post2[l], 0);
        CUDA_CHECK(cudaEventRecord(ev_free[cur], 0));

        int next_l = l + 1;
        while (next_l < g_num_layers && is_skip(next_l))
          next_l++;

        int nxt = 1 - cur;
        if (next_l < g_num_layers) {
          CUDA_CHECK(cudaStreamWaitEvent(s_copy, ev_free[nxt]));
          upload_layer_async(next_l, d_layer_w + (size_t)nxt * layer_w_size);
          CUDA_CHECK(cudaEventRecord(ev_upload[nxt], s_copy));
        }

        cur = nxt;
      }
    }

    cudaEventRecord(ep);
    cudaEventSynchronize(ep);
    float ms;
    cudaEventElapsedTime(&ms, es, ep);
    tms += ms;
  }
};

void print_help() {
  printf("Mandelbrot Inference Engine v6 — CUDA Graphs + Kernel Fusion + "
         "Layer Skip\n");
  printf("  Custom CUDA LLM inference for GGUF models\n\n");
  printf("USAGE:\n");
  printf("  infer_v5.exe --model <path> [options]\n\n");
  printf("OPTIONS:\n");
  printf("  --model <path>   GGUF model file (required)\n");
  printf("  --skip <N,...>    Skip layer(s) during inference "
         "(comma-separated)\n");
  printf("  --batch-test     Run all layer-skip tests in one load\n");
  printf("  --pipe           Pipe mode (minimal output, for scripts)\n");
  printf("  --help           Show this message\n\n");
  printf("EXAMPLES:\n");
  printf("  # Interactive chat (via chat_v3.py)\n");
  printf("  python chat_v3.py model.gguf\n\n");
  printf("  # Generate from token 311, 20 steps\n");
  printf("  echo \"311 20\" | infer_v5.exe --model model.gguf\n\n");
  printf("  # Run layer-skip batch experiment\n");
  printf("  echo \"311 500 8\" | infer_v5.exe --model model.gguf "
         "--batch-test\n\n");
  printf("  # Skip layers 12,14,16 (for 14B model)\n");
  printf("  echo \"311 20\" | infer_v5.exe --model model.gguf --skip "
         "12,14,16\n\n");
  printf("SUPPORTED MODELS:\n");
  printf("  Qwen2.5 (0.5B/1.5B/3B/7B/14B), Llama-3.2 (1B)\n");
  printf("  Layers auto-detected from GGUF\n");
  printf("SUPPORTED FORMATS:\n");
  printf("  Q4_K, Q5_0, Q6_K, Q8_0\n");
}

int main(int argc, char **argv) {
  setvbuf(stdout, NULL, _IONBF, 0);
  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
      print_help();
      return 0;
    } else if (strcmp(argv[i], "--skip") == 0 && i + 1 < argc) {
      char *tok = strtok(argv[++i], ",");
      while (tok && g_nskip < 32) {
        g_skip_layers[g_nskip++] = atoi(tok);
        tok = strtok(NULL, ",");
      }
    } else if (strcmp(argv[i], "--batch-test") == 0) {
      g_batch_test = true;
      g_pipe = true;
    } else if (strcmp(argv[i], "--debug") == 0) {
      g_debug = true;
    } else if (strcmp(argv[i], "--pipe") == 0) {
      g_pipe = true;
    } else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
      g_model_path = argv[++i];
    }
  }

  if (!g_model_path) {
    printf("ERROR: --model <path> is required. Use --help for usage.\n");
    return 1;
  }

  if (!g_pipe)
    printf("Mandelbrot Inference Engine v6 — CUDA Graphs + Kernel Fusion + "
           "Layer Skip\n\n");
  if (!g_pipe)
    printf("Model: %s\n", g_model_path);

  HANDLE hF = CreateFileA(g_model_path, GENERIC_READ, FILE_SHARE_READ, NULL,
                          OPEN_EXISTING, 0, NULL);
  if (hF == INVALID_HANDLE_VALUE) {
    printf("ERROR: Cannot open model file: %s\n", g_model_path);
    return 1;
  }
  HANDLE hM = CreateFileMapping(hF, NULL, PAGE_READONLY, 0, 0, NULL);
  char *base = (char *)MapViewOfFile(hM, FILE_MAP_READ, 0, 0, 0);

  uint32_t ver = *(uint32_t *)(base + 4);
  uint64_t tc = *(uint64_t *)(base + 8), kc = *(uint64_t *)(base + 16);
  if (!g_pipe)
    printf("GGUF v%d | %llu tensors\n", ver, (unsigned long long)tc);

  char *p = base + 24;
  int meta_head_count = 0, meta_head_count_kv = 0;
  float meta_rope_theta = 0;
  for (uint64_t i = 0; i < kc; i++) {
    char *key = gs(p);
    uint32_t t = *(uint32_t *)p;
    p += 4;
    int val = 0;
    float fval = 0;
    bool got = false, is_float = false;
    if (t == 4 || t == 5) {
      val = *(int32_t *)p;
      p += 4;
      got = true;
    } else if (t == 6) {
      fval = *(float *)p;
      p += 4;
      got = true;
      is_float = true;
    } else if (t == 10 || t == 11) {
      val = (int)*(int64_t *)p;
      p += 8;
      got = true;
    } else if (t == 12) {
      fval = (float)*(double *)p;
      p += 8;
      got = true;
      is_float = true;
    }
    if (got) {
      int v = is_float ? (int)fval : val;
      if (strstr(key, "head_count_kv"))
        meta_head_count_kv = v;
      else if (strstr(key, "head_count") && !strstr(key, "head_count_kv"))
        meta_head_count = v;
      else if (strstr(key, "rope.freq_base"))
        meta_rope_theta = is_float ? fval : (float)val;
    }
    if (!got) {
      switch (t) {
      case 0:
      case 1:
      case 7:
        p += 1;
        break;
      case 2:
      case 3:
        p += 2;
        break;
      case 8:
        delete[] gs(p);
        break;
      case 9: {
        uint32_t at = *(uint32_t *)p;
        p += 4;
        uint64_t ac = *(uint64_t *)p;
        p += 8;
        for (uint64_t a = 0; a < ac; a++) {
          if (at == 8)
            delete[] gs(p);
          else
            p += 4;
        }
        break;
      }
      case 12:
        p += 8;
        break;
      default:
        p += 4;
      }
    }
    delete[] key;
  }
  for (uint64_t i = 0; i < tc; i++) {
    char *name = gs(p);
    uint32_t nd = *(uint32_t *)p;
    p += 4;
    uint64_t dims[2] = {1, 1};
    for (uint32_t d = 0; d < nd; d++)
      dims[d] = *(uint64_t *)p, p += 8;
    uint32_t ty = *(uint32_t *)p;
    p += 4;
    uint64_t off = *(uint64_t *)p;
    p += 8;
    tensors[name] = {off, ty, dims[0], dims[1]};
    delete[] name;
  }
  for (auto &kv : tensors) {
    if (!g_pipe && (kv.first.find("output.") != std::string::npos ||
                    kv.first.find("token_embd") != std::string::npos ||
                    kv.first.find("blk.0.") != std::string::npos))
      printf("  TENSOR %s type=%u dims=[%llu,%llu]\n", kv.first.c_str(),
             kv.second.type, (unsigned long long)kv.second.ne[0],
             (unsigned long long)kv.second.ne[1]);
  }
  uint64_t dstart = (uint64_t)(p - base);
  uint64_t dstart_aligned = (dstart + 31) & ~31;
  if (!g_pipe)
    printf("Data section: %llu (%.2f MB)\n", (unsigned long long)dstart_aligned,
           dstart_aligned / 1e6);

  {
    int max_blk = -1;
    for (auto it = tensors.begin(); it != tensors.end(); ++it) {
      const std::string &name = it->first;
      if (name.compare(0, 4, "blk.") == 0) {
        int l = atoi(name.c_str() + 4);
        if (l > max_blk)
          max_blk = l;
      }
    }
    g_num_layers = max_blk + 1;
    if (!g_pipe)
      printf("Detected %d layers\n", g_num_layers);
  }

  {
    auto t = tensors.find("blk.0.attn_norm.weight");
    if (t != tensors.end())
      g_NE = (int)t->second.ne[0];

    t = tensors.find("blk.0.ffn_gate.weight");
    if (t != tensors.end())
      g_FF = (int)t->second.ne[1];

    t = tensors.find("output.weight");
    if (t != tensors.end())
      g_VOC = (int)t->second.ne[1];
    else {
      t = tensors.find("token_embd.weight");
      if (t != tensors.end())
        g_VOC = (int)t->second.ne[1];
    }

    int nk_hd = 0;
    t = tensors.find("blk.0.attn_k.bias");
    if (t != tensors.end())
      nk_hd = (int)t->second.ne[0];
    else {
      t = tensors.find("blk.0.attn_k.weight");
      if (t != tensors.end())
        nk_hd = (int)t->second.ne[1];
    }

    if (meta_head_count > 0) {
      g_HD = g_NE / meta_head_count;
      g_NH = meta_head_count;
      g_NK = meta_head_count_kv > 0 ? meta_head_count_kv : nk_hd / g_HD;
    } else if (g_NE % 128 == 0 && nk_hd % 128 == 0)
      g_HD = 128;
    else if (g_NE % 64 == 0 && nk_hd % 64 == 0)
      g_HD = 64;

    if (meta_head_count <= 0) {
      g_NH = g_NE / g_HD;
      g_NK = nk_hd / g_HD;
    }

    if (!g_pipe) {
      printf("Auto-detected: NE=%d NH=%d NK=%d HD=%d FF=%d VOC=%d", g_NE, g_NH,
             g_NK, g_HD, g_FF, g_VOC);
      if (meta_rope_theta > 0) {
        g_THETA = meta_rope_theta;
        printf(" theta=%.0f", g_THETA);
      }
      printf("\n");
    }
  }

  Engine eng(base, dstart_aligned);
  if (g_pipe) {
    printf("OK\n");
    fflush(stdout);
  }

  if (g_nskip > 0 && !g_pipe) {
    printf("Skip layers: ");
    for (int i = 0; i < g_nskip; i++)
      printf("%d ", g_skip_layers[i]);
    printf("(%d/%d skipped, %.0f%%)\n", g_nskip, g_num_layers,
           100.0f * g_nskip / g_num_layers);
  }

  if (g_batch_test) {
    char line[4096];
    if (!fgets(line, sizeof(line), stdin))
      return 1;
    int input_tokens[128], nt = 0;
    char *tok = strtok(line, " \t\r\n");
    while (tok && nt < 128) {
      input_tokens[nt++] = atoi(tok);
      tok = strtok(NULL, " \t\r\n");
    }
    int gen = nt > 1 ? input_tokens[--nt] : 20;
    if (gen <= 0)
      gen = 20;

    if (!g_pipe) {
      printf("Batch test: %d input tokens, %d gen steps\n", nt, gen);
    }

    auto run_and_collect = [&](int skip_l, char *label) {
      g_nskip = (skip_l >= 0) ? 1 : 0;
      g_skip_layers[0] = skip_l;
      eng.reset();
      int tokens_collected[512], nc = 0;

      eng.forward_batch_prefill(input_tokens, nt);

      eng.lm_head(0.7f, 40, 0.9f);
      int top = eng.sample(0.7f, 40, 0.9f);
      tokens_collected[nc++] = top;

      for (int s = nt + 1; s < nt + gen; s++) {
        eng.forward_single(top, s);
        eng.lm_head(0.7f, 40, 0.9f);
        top = eng.sample(0.7f, 40, 0.9f);
        tokens_collected[nc++] = top;
      }

      printf("%s:", label);
      for (int i = 0; i < nc; i++) {
        if (i > 0)
          printf(",");
        printf("%d", tokens_collected[i]);
      }
      printf("\n");
      fflush(stdout);
    };

    run_and_collect(-1, (char *)"BASELINE");
    for (int l = 0; l < g_num_layers; l++) {
      char lbuf[16];
      sprintf(lbuf, "SKIP%d", l);
      run_and_collect(l, lbuf);
    }
    printf("DONE\n");
    fflush(stdout);

    UnmapViewOfFile(base);
    CloseHandle(hM);
    CloseHandle(hF);
    return 0;
  }

  if (!g_pipe) {
    printf("Interactive generation — type space-separated token IDs, or "
           "Ctrl+C to exit\n");
    printf("Quick start: pressing Enter generates from token 0 for 20 steps\n");
    printf("Sampling: temperature=0.7, top_k=40, top_p=0.9\n\n");
  }

  char line[4096];
  while (true) {
    if (g_pipe) {
      if (!fgets(line, sizeof(line), stdin))
        break;
    } else {
      printf("prompt tokens> ");
      fflush(stdout);
      if (!fgets(line, sizeof(line), stdin))
        break;
    }
    int tokens[256], nt = 0;
    char *tok = strtok(line, " \t\r\n");
    if (!tok) {
      if (!g_pipe) {
        tokens[0] = 0;
        nt = 1;
      } else
        break;
    } else
      while (tok && nt < 256) {
        tokens[nt++] = atoi(tok);
        tok = strtok(NULL, " \t\r\n");
      }
    if (nt == 0)
      break;

    int gen = 20;
    if (g_pipe) {
      if (!fgets(line, sizeof(line), stdin))
        break;
    } else {
      printf("generate steps> ");
      fflush(stdout);
      if (!fgets(line, sizeof(line), stdin))
        break;
    }
    int gn = atoi(line);
    if (gn > 0)
      gen = gn;

    if (!g_pipe)
      printf("\nGenerating %d steps from %d token(s)\n", gen, nt);
    eng.tms = 0;

    if (g_debug) {
      eng.reset();
      eng.tms = 0;
      for (int pi = 0; pi < nt; pi++)
        eng.forward_single(tokens[pi], pi);

      float *emb_single = new float[g_NE];
      CUDA_CHECK(cudaMemcpy(emb_single, eng.d_emb, g_NE * sizeof(float),
                            cudaMemcpyDeviceToHost));
      double t_single = eng.tms;

      eng.reset();
      eng.tms = 0;
      eng.forward_batch_prefill(tokens, nt);

      float *emb_batch = new float[g_NE];
      CUDA_CHECK(cudaMemcpy(emb_batch, eng.d_emb, g_NE * sizeof(float),
                            cudaMemcpyDeviceToHost));
      double t_batch = eng.tms;

      printf("DEBUG: forward_single=%.0fms forward_batch_prefill=%.0fms\n",
             t_single, t_batch);
      float max_diff = 0;
      int diff_count = 0;
      for (int i = 0; i < g_NE; i++) {
        float diff = fabsf(emb_single[i] - emb_batch[i]);
        if (diff > 1e-3f) {
          diff_count++;
          if (diff > max_diff)
            max_diff = diff;
          if (diff_count <= 10)
            printf("  d_emb[%d]: single=%.6f batch=%.6f diff=%.6f\n", i,
                   emb_single[i], emb_batch[i], diff);
        }
      }
      printf("  max_diff=%.6f diff_count=%d/%d\n", max_diff, diff_count, g_NE);

      delete[] emb_single;
      delete[] emb_batch;
    } else {
      eng.reset();
      eng.forward_batch_prefill(tokens, nt);
    }

    eng.lm_head(0.7f, 40, 0.9f);
    int top = eng.sample(0.7f, 40, 0.9f);

    if (!g_pipe)
      printf("  [%2d] token=%-5d\n", nt - 1, top);
    else {
      printf("%d\n", top);
      fflush(stdout);
    }

    int output[256], no = 0;
    output[no++] = top;

    int total_fwd = nt + gen;

    for (int s = nt; s < nt + gen; s++) {
      eng.forward_single(top, s);
      eng.lm_head(0.7f, 40, 0.9f);
      top = eng.sample(0.7f, 40, 0.9f);

      if (!g_pipe)
        printf("  [%2d] token=%-5d\n", s, top);
      output[no++] = top;

      if (g_pipe) {
        printf("%d\n", top);
        fflush(stdout);
      }
    }

    if (!g_pipe) {
      double avg = eng.tms / total_fwd;
      printf("  (%.0f ms/tok over %d calls)\n\n", avg, total_fwd);
      eng.reset_timer();
    }
  }

  UnmapViewOfFile(base);
  CloseHandle(hM);
  CloseHandle(hF);
  return 0;
}
