#include <cuda_bf16.h>
#include <cuda_fp8.h>
using B = __nv_bfloat16;

// All launches share ATen's default stream on the inference thread.
// Both dimensions are multiples of 32. Padding offsets successive rows
// by one shared memory bank when a warp reads a column.
__global__ void transpose_tiles(const unsigned short *src, unsigned short *dst, int rows, int cols)
{
    __shared__ unsigned short tile[32][34];
    int x = threadIdx.x, y = threadIdx.y;
    int col = blockIdx.x % (cols / 32) * 32, row = blockIdx.x / (cols / 32) * 32;
#pragma unroll
    for (int j = 0; j < 32; j += 8)
        tile[y + j][x] = src[(row + y + j) * cols + col + x];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 32; j += 8)
        dst[(col + y + j) * rows + row + x] = tile[x][y + j];
}

extern "C" int transpose_bf16(void *src, void *dst, int rows, int cols)
{
    transpose_tiles<<<rows * cols / 1024, dim3(32, 8)>>>((const unsigned short *)src, (unsigned short *)dst, rows, cols);
    return cudaGetLastError();
}

__device__ float sumWarp(float x)
{
    for (int d = 16; d; d /= 2)
        x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}

__global__ void normalize(B *x, B *y, const float *mod, const B *delta, const float *gate, const float *bias)
{
    constexpr int D = 2560;
    int t = threadIdx.x, base = blockIdx.x * D;
    float values[10], sum = 0, sq = 0;
#pragma unroll
    for (int j = 0; j < 10; j++)
    {
        int c = t + j * 256, i = base + c;
        B a = x[i];
        if (delta)
        {
            a = B(float(a) + float(delta[i]) * gate[c]);
            if (bias)
                a = B(float(a) + bias[c]);
            x[i] = a;
        }
        float v = float(a);
        values[j] = v;
        sum += v;
        sq += v * v;
    }
    __shared__ float sums[8], squares[8];
    sum = sumWarp(sum);
    sq = sumWarp(sq);
    if (t % 32 == 0)
    {
        sums[t / 32] = sum;
        squares[t / 32] = sq;
    }
    __syncthreads();
    float mean = sumWarp(t % 32 < 8 ? sums[t % 32] : 0.f) / D;
    float inv = rsqrtf(fmaxf(0.f, sumWarp(t % 32 < 8 ? squares[t % 32] : 0.f) / D - mean * mean) + 1e-5f);
#pragma unroll
    for (int j = 0; j < 10; j++)
    {
        int c = t + j * 256;
        y[base + c] = B((values[j] - mean) * inv * (1.f + mod[D + c]) + mod[c]);
    }
}

__global__ void rotate(B *data, const B *w, const float2 *rope)
{
    int head = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    B *x = data + head * 128;
    float a[4], s = 0;
#pragma unroll
    for (int j = 0; j < 4; j++)
    {
        float v = float(x[lane * 4 + j]);
        a[j] = v;
        s += v * v;
    }
    float inv = rsqrtf(sumWarp(s) / 128.f + 1.1920929e-7f);
#pragma unroll
    for (int j = 0; j < 4; j += 2)
    {
        int c = lane * 4 + j;
        float2 f = rope[(head / 20) * 64 + c / 2];
        float u = a[j] * inv * float(w[c]), v = a[j + 1] * inv * float(w[c + 1]);
        x[c] = B(u * f.x - v * f.y);
        x[c + 1] = B(v * f.x + u * f.y);
    }
}

// Positive BF16 values sort by their unsigned bit patterns. Reduce groups
// of eight per thread and write one scale candidate per block.
__global__ void absmax(const uint4 *src, unsigned *scale, int count)
{
    unsigned m = 0;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < count; i += gridDim.x * 256)
    {
        uint4 v = src[i];
        unsigned a[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; j++)
            m = max(m, max(a[j] & 0x7fffu, (a[j] >> 16) & 0x7fffu));
    }
    __shared__ unsigned partial[8];
    for (int d = 16; d; d /= 2)
        m = max(m, __shfl_xor_sync(0xffffffff, m, d));
    if (threadIdx.x % 32 == 0)
        partial[threadIdx.x / 32] = m;
    __syncthreads();
    if (threadIdx.x == 0)
    {
        for (int j = 0; j < 8; j++)
            m = max(m, partial[j]);
        atomicMax(scale, __float_as_uint(fmaxf(1e-12f, __uint_as_float(m << 16)) / 448.f));
    }
}

__global__ void pack(const B *x, __nv_fp8_e4m3 *y, const float *scale)
{
    int i = blockIdx.x * 256 + threadIdx.x;
    y[i] = __nv_fp8_e4m3(float(x[i]) / scale[0]);
}

extern "C" int ada(void *x, void *y, void *m, void *d, void *g, void *b)
{
    normalize<<<4096, 256>>>((B *)x, (B *)y, (float *)m, (B *)d, (float *)g, (float *)b);
    return cudaGetLastError();
}
extern "C" int rms(void *x, void *w, void *r)
{
    rotate<<<4096 * 20 / 4, 128>>>((B *)x, (B *)w, (float2 *)r);
    return cudaGetLastError();
}
extern "C" int quant(void *x, void *y, void *s, int n)
{
    auto err = cudaMemsetAsync(s, 0, sizeof(float));
    if (err != cudaSuccess)
        return err;
    absmax<<<2048, 256>>>((const uint4 *)x, (unsigned *)s, n / 8);
    pack<<<n / 256, 256>>>((B *)x, (__nv_fp8_e4m3 *)y, (float *)s);
    return cudaGetLastError();
}
