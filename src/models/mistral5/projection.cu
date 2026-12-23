// Modified from NInfer-all (0c54e9c) for Mistral 5 Nano on two Tesla V100: see MODIFICATIONS.md.
// The BF16 projections of a few tokens: several matrices with one input in one launch, so that a
// decode step streams a layer's weights without a launch's ramp for each matrix.
#include "models/mistral5/device_math.cuh"

#include "core/device_launch.h"
#include "ops/hyper_connection/coded_bf16.cuh"
#include "ops/kv_cache/fp8_e4m3_row_codec.cuh"
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <cstdlib>

namespace ninfer::models::mistral5::kernels {
namespace {

// A warp's rows, a load's columns. Two rows a warp instead of four spread a call's rows over twice
// the warps: 256 greedy tokens with drafts and host experts spent 1,564 instead of 1,772 ms in the
// projections on a Quadro RTX 6000 and 762 instead of 801 ms on an RTX 3090, the same answers; one
// row a warp took 1,571 and 758 ms.
#ifndef NINFER_WARP_ROWS
#define NINFER_WARP_ROWS 2
#endif
constexpr int kWarpRows = NINFER_WARP_ROWS, kChunk = 256;
// The most input bytes a block stages in shared memory (the limit without an opt-in).
constexpr std::size_t kStagedBytes = 48 << 10;

// Volta: calls of one to four tokens each have a kernel that knows their number.
#if defined(NINFER_TIER_VOLTA) && !defined(NINFER_LOOSE_TOKENS)
constexpr bool kExactTokens = true;
#else
constexpr bool kExactTokens = false;
#endif

struct Parts {
    Projection at[projection_parts];
    int count = 0;
};

// A row's storage: BF16 words, their 12-bit form (ops/hyper_connection/coded_bf16.cuh), or MXFP8.
enum class Form { Words, Coded, Mxfp8 };

// Eight columns of a warp's rows: words() as BF16 words, values() (MXFP8) as four FP32 pairs.
template <Form F>
struct Columns;

template <>
struct Columns<Form::Words> {
    uint4 w[kWarpRows];

    __device__ __forceinline__ void load(const unsigned char* at, int r, int cols, int c,
                                         int lane) {
        w[r] = *reinterpret_cast<const uint4*>(at + std::int64_t(r) * cols * 2 + 512 * c +
                                               16 * lane);
    }

    __device__ __forceinline__ uint4 words(int r, int) const { return w[r]; }
};

template <>
struct Columns<Form::Coded> {
    uint2 low[kWarpRows];
    unsigned codes[kWarpRows];
    uint4 tail[kWarpRows];

    __device__ __forceinline__ void load(const unsigned char* at, int r, int cols, int c,
                                         int lane) {
        constexpr std::int64_t bytes = ops::detail::kCodedBytes<kChunk>;
        const auto* p = at + (std::int64_t(r) * (cols / kChunk) + c) * bytes;
        low[r]        = *reinterpret_cast<const uint2*>(p + 8 * lane);
        codes[r]      = *reinterpret_cast<const unsigned*>(p + kChunk + 4 * lane);
        tail[r]       = *reinterpret_cast<const uint4*>(p + kChunk / 2 * 3);
    }

    __device__ __forceinline__ uint4 words(int r, int lane) const {
        uint4 out = ops::detail::coded_words(low[r].x, low[r].y, codes[r],
                                             ops::detail::coded_base4(tail[r]));
        for (int k = 0; k < ops::detail::coded_exceptions(tail[r]); ++k) {
            const unsigned record = ops::detail::coded_exception(tail[r], k);
            const int index       = int(record & 511u) - 8 * lane;
            if (index < 0 || index >= 8) { continue; }
            unsigned& word  = index < 4 ? (index < 2 ? out.x : out.y) : (index < 6 ? out.z : out.w);
            const int shift = index & 1 ? 24 : 8;
            word            = (word & ~(0x7fu << shift)) | (record >> 9) << shift;
        }
        return out;
    }
};

// A code read as FP16 times 2^-8 (ops' x2m8 expansion) times its group's scale times 2^8 is the
// value exactly, as FP32: the value of the matrix's decoded BF16 word.
template <>
struct Columns<Form::Mxfp8> {
    uint2 codes[kWarpRows];
    unsigned scale[kWarpRows];

    __device__ __forceinline__ void load(const unsigned char* at, const unsigned char* scales,
                                         int row, int r, int cols, int c, int lane) {
        codes[r] = *reinterpret_cast<const uint2*>(at + std::int64_t(r) * cols + kChunk * c +
                                                   8 * lane);
        scale[r] = scales[std::int64_t(row) * (cols / 32) + kChunk / 32 * c + lane / 4];
    }

    __device__ __forceinline__ void values(int r, float2 (&v)[4]) const {
        const float s = __uint_as_float((scale[r] + 8u) << 23); // the exponent times 2^8
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned word = j < 2 ? codes[r].x : codes[r].y;
            const float2 x = __half22float2(ops::kv_cache_fp8_code2_to_half2_x2m8(word >> 16 * (j & 1)));
            v[j]           = {x.x * s, x.y * s};
        }
    }
};

// Warp w of a block holds kWarpRows rows, each as 32 partial FP32 sums; lane l multiplies columns
// 8 l .. 8 l + 7 of every 256, the next 256 already on their way. With S the block first copies the
// call's input rows to shared memory, where its eight warps read them: they no longer bring every
// token's columns of the next two chunks through L1 into registers, as many bytes as the weights
// they stream or more, and the registers this frees let three blocks of four warps share an SM.
template <int N, Form F, bool S>
__device__ __forceinline__ void project_rows(const Projection& part, int first,
                                             const B* __restrict__ x, int cols, int n) {
    const int lane = threadIdx.x & 31, chunks = cols / kChunk;
    const std::int64_t row_bytes = F == Form::Coded ? chunks * ops::detail::kCodedBytes<kChunk>
                                   : F == Form::Mxfp8 ? std::int64_t(cols)
                                                      : std::int64_t(cols) * 2;
    const auto* w = static_cast<const unsigned char*>(part.weights.data) + first * row_bytes;
    const auto* v = reinterpret_cast<const uint4*>(x) + lane;

    extern __shared__ uint4 staged[]; // S: the call's n input rows
    struct Chunk {
        Columns<F> w;
        uint4 x[S ? 1 : N]; // !S: each token's eight columns
    };

    const auto load = [&](Chunk& z, int c) {
        if (c >= chunks) { return; }
#pragma unroll
        for (int r = 0; r < kWarpRows; ++r) {
            if (first + r >= part.rows) { continue; }
            if constexpr (F == Form::Mxfp8) {
                z.w.load(w, static_cast<const unsigned char*>(part.weights.scales), first + r, r,
                         cols, c, lane);
            } else {
                z.w.load(w, r, cols, c, lane);
            }
        }
        if constexpr (!S) {
#pragma unroll
            for (int t = 0; t < N; ++t) {
                if (t < n) { z.x[t] = v[t * (cols / 8) + 32 * c]; }
            }
        }
    };
    float sum[kWarpRows][N] = {};
    Chunk even{}, odd{};
    const auto add = [&](const Chunk& z, int c) {
        if (c >= chunks) { return; }
        if constexpr (S) { // the weights first, then each token's input read once from shared memory
            float2 wv[kWarpRows][4];
#pragma unroll
            for (int r = 0; r < kWarpRows; ++r) {
                if constexpr (F == Form::Mxfp8) {
                    z.w.values(r, wv[r]);
                } else {
                    const uint4 words = z.w.words(r, lane);
                    wv[r][0] = pair_of(words.x), wv[r][1] = pair_of(words.y);
                    wv[r][2] = pair_of(words.z), wv[r][3] = pair_of(words.w);
                }
            }
#pragma unroll
            for (int t = 0; t < N; ++t) {
                if (t >= n) { continue; }
                const uint4 in = staged[t * (cols / 8) + 32 * c + lane];
                const float2 p = pair_of(in.x), q = pair_of(in.y), s = pair_of(in.z),
                             u = pair_of(in.w);
#pragma unroll
                for (int r = 0; r < kWarpRows; ++r) {
                    const float2 a = wv[r][0], b = wv[r][1], d = wv[r][2], e = wv[r][3];
                    float f = sum[r][t];
                    f = fmaf(a.x, p.x, f), f = fmaf(a.y, p.y, f);
                    f = fmaf(b.x, q.x, f), f = fmaf(b.y, q.y, f);
                    f = fmaf(d.x, s.x, f), f = fmaf(d.y, s.y, f);
                    f = fmaf(e.x, u.x, f), f = fmaf(e.y, u.y, f);
                    sum[r][t] = f;
                }
            }
            return;
        }
#pragma unroll
        for (int r = 0; r < kWarpRows; ++r) {
            float2 a, b, d, e;
            if constexpr (F == Form::Mxfp8) {
                float2 w[4];
                z.w.values(r, w);
                a = w[0], b = w[1], d = w[2], e = w[3];
            } else {
                const uint4 words = z.w.words(r, lane);
                a = pair_of(words.x), b = pair_of(words.y), d = pair_of(words.z), e = pair_of(words.w);
            }
#pragma unroll
            for (int t = 0; t < N; ++t) {
                const float2 p = pair_of(z.x[t].x), q = pair_of(z.x[t].y), s = pair_of(z.x[t].z),
                             u = pair_of(z.x[t].w);
                float f        = sum[r][t];
                f = fmaf(a.x, p.x, f), f = fmaf(a.y, p.y, f);
                f = fmaf(b.x, q.x, f), f = fmaf(b.y, q.y, f);
                f = fmaf(d.x, s.x, f), f = fmaf(d.y, s.y, f);
                f = fmaf(e.x, u.x, f), f = fmaf(e.y, u.y, f);
                sum[r][t] = f;
            }
        }
    };
    load(even, 0);
    load(odd, 1);
    if constexpr (S) {
        const auto* in = reinterpret_cast<const uint4*>(x);
        for (int i = int(threadIdx.x); i < n * cols / 8; i += int(blockDim.x)) { staged[i] = in[i]; }
        __syncthreads();
    }
    for (int c = 0; c < chunks; c += 2) {
        Chunk now = even;
        load(even, c + 2);
        add(now, c);
        now = odd;
        load(odd, c + 3);
        add(now, c + 1);
    }
#pragma unroll
    for (int r = 0; r < kWarpRows; ++r) {
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const float z = warp_sum(sum[r][t]);
            if (lane || t >= n || first + r >= part.rows) { continue; }
            const std::int64_t at = std::int64_t(t) * (part.stride ? part.stride : part.rows) + first + r;
            if (part.fp32) {
                static_cast<float*>(part.out)[at] = z;
            } else {
                static_cast<B*>(part.out)[at] = __float2bfloat16_rn(z);
            }
        }
    }
}

// A block's warps: four with the inputs staged, eight without.
template <bool S>
constexpr int kWarps = S ? 4 : 8;

int blocks_of(const Parts& parts, int rows) {
    int blocks = 0;
    for (int i = 0; i < parts.count; ++i) { blocks += (parts.at[i].rows + rows - 1) / rows; }
    return blocks;
}

// Block b: kWarpRows kWarps<S> rows of one matrix. Only a call with an MXFP8 part takes the kernel
// with the MXFP8 reader, so that BF16 and 12-bit calls run the code they run without it. A block of
// rows of one part reads one form, so all its threads reach the staging's barrier (project_rows).
template <int N, bool Mxfp8, bool S>
__global__ void __launch_bounds__(32 * kWarps<S>)
    project_kernel(Parts parts, const B* __restrict__ x, int cols, int n) {
    constexpr int kRows = kWarps<S> * kWarpRows;
    int tile = blockIdx.x, which = 0;
    while (tile >= (parts.at[which].rows + kRows - 1) / kRows) {
        tile -= (parts.at[which++].rows + kRows - 1) / kRows;
    }
    const Projection& part = parts.at[which];
    const int first        = tile * kRows + (threadIdx.x >> 5) * kWarpRows;
    if constexpr (kExactTokens && N <= 4) { n = N; }
    if (part.weights.coded) {
        project_rows<N, Form::Coded, S>(part, first, x, cols, n);
    } else if (Mxfp8 && part.weights.scales) {
        project_rows<N, Form::Mxfp8, S>(part, first, x, cols, n);
    } else {
        project_rows<N, Form::Words, S>(part, first, x, cols, n);
    }
}

// One to four tokens' inputs that fit in 48 KiB wait in shared memory, read by blocks of four warps
// (S): three such blocks share an SM where one block of eight warps with the inputs in registers
// fits, and the last wave of a grid is half as coarse.
template <bool Mxfp8, bool S>
void launch_projection(const Parts& parts, bool coded, const B* x, int cols, int n,
                       std::size_t staged, cudaStream_t stream) {
    const int blocks = blocks_of(parts, kWarps<S> * kWarpRows), threads = 32 * kWarps<S>;
    if (n == 1) {
        project_kernel<1, Mxfp8, S><<<blocks, threads, staged, stream>>>(parts, x, cols, n);
    } else if (n == 2 && (!coded || kExactTokens)) { // on Blackwell the kernel for four reads 12-bit words faster
        project_kernel<2, Mxfp8, S><<<blocks, threads, staged, stream>>>(parts, x, cols, n);
    } else if (n == 3 && kExactTokens) {
        project_kernel<3, Mxfp8, S><<<blocks, threads, staged, stream>>>(parts, x, cols, n);
    } else if (n <= 4) {
        project_kernel<4, Mxfp8, S><<<blocks, threads, staged, stream>>>(parts, x, cols, n);
    } else if constexpr (!S) {
        project_kernel<8, Mxfp8, false><<<blocks, threads, 0, stream>>>(parts, x, cols, n);
    }
}

// A call whose parts are all MXFP8: the reader alone, so that its registers leave room for
// MINB blocks of WARPS warps on a multiprocessor. Each warp keeps its four rows and its columns:
// the same sums, bit for bit.
template <int N, int WARPS, int MINB>
__global__ void __launch_bounds__(WARPS * 32, MINB)
    project_mxfp8_kernel(Parts parts, const B* __restrict__ x, int cols, int n) {
    constexpr int rows_per_block = WARPS * kWarpRows;
    int tile = blockIdx.x, which = 0;
    while (tile >= (parts.at[which].rows + rows_per_block - 1) / rows_per_block) {
        tile -= (parts.at[which++].rows + rows_per_block - 1) / rows_per_block;
    }
    const Projection& part = parts.at[which];
    const int first        = tile * rows_per_block + (threadIdx.x >> 5) * kWarpRows;
    if constexpr (kExactTokens && N <= 4) { n = N; }
    project_rows<N, Form::Mxfp8, false>(part, first, x, cols, n);
}

// A call whose parts are all 12-bit BF16: the 12-bit reader alone, registers bounded the same way.
template <int N, int WARPS, int MINB>
__global__ void __launch_bounds__(WARPS * 32, MINB)
    project_coded_kernel(Parts parts, const B* __restrict__ x, int cols, int n) {
    constexpr int rows_per_block = WARPS * kWarpRows;
    int tile = blockIdx.x, which = 0;
    while (tile >= (parts.at[which].rows + rows_per_block - 1) / rows_per_block) {
        tile -= (parts.at[which++].rows + rows_per_block - 1) / rows_per_block;
    }
    const Projection& part = parts.at[which];
    const int first        = tile * rows_per_block + (threadIdx.x >> 5) * kWarpRows;
    if constexpr (kExactTokens && N <= 4) { n = N; }
    project_rows<N, Form::Coded, false>(part, first, x, cols, n);
}

template <int N>
void launch_coded(const Parts& parts, const B* x, int cols, int n, cudaStream_t stream) {
    static const int env_warps = [] { const char* e = getenv("PJC_WARPS"); return e ? atoi(e) : 0; }();
    static const int env_minb  = [] { const char* e = getenv("PJC_MINB"); return e ? atoi(e) : 0; }();
    int total = 0;
    for (int i = 0; i < parts.count; ++i) { total += parts.at[i].rows; }
    const int warps = env_warps ? env_warps : 4;
    const int minb  = env_minb ? env_minb : 3;
    auto blocks = [&](int rpb) {
        int b = 0;
        for (int i = 0; i < parts.count; ++i) { b += (parts.at[i].rows + rpb - 1) / rpb; }
        return b;
    };
#define PJ(W, M) if (warps == W && minb == M) { project_coded_kernel<N, W, M><<<blocks(W * kWarpRows), W * 32, 0, stream>>>(parts, x, cols, n); return; }
    PJ(8, 1) PJ(8, 2) PJ(4, 2) PJ(4, 3) PJ(4, 4) PJ(2, 6) PJ(2, 8)
#undef PJ
    project_coded_kernel<N, 8, 2><<<blocks(8 * kWarpRows), 256, 0, stream>>>(parts, x, cols, n);
}

template <int N>
void launch_mxfp8(const Parts& parts, const B* x, int cols, int n, cudaStream_t stream) {
    static const int env_warps = [] { const char* e = getenv("PJ_WARPS"); return e ? atoi(e) : 0; }();
    static const int env_minb  = [] { const char* e = getenv("PJ_MINB"); return e ? atoi(e) : 0; }();
    int total = 0;
    for (int i = 0; i < parts.count; ++i) { total += parts.at[i].rows; }
    // Measured on V100 for four tokens: large calls fill the GPU with 8 warps and two blocks a
    // multiprocessor; small ones (3 or 4 thousand rows) need smaller blocks to cover all of them.
    const int warps = env_warps ? env_warps : 4;
    const int minb  = env_minb ? env_minb : 3;
    auto blocks = [&](int rpb) {
        int b = 0;
        for (int i = 0; i < parts.count; ++i) { b += (parts.at[i].rows + rpb - 1) / rpb; }
        return b;
    };
#define PJ(W, M) if (warps == W && minb == M) { project_mxfp8_kernel<N, W, M><<<blocks(W * kWarpRows), W * 32, 0, stream>>>(parts, x, cols, n); return; }
    PJ(8, 1) PJ(8, 2) PJ(8, 3) PJ(4, 2) PJ(4, 3) PJ(4, 4) PJ(4, 5) PJ(2, 6) PJ(2, 8)
#undef PJ
    project_mxfp8_kernel<N, 8, 2><<<blocks(8 * kWarpRows), 256, 0, stream>>>(parts, x, cols, n);
}

template <bool Mxfp8>
void launch_projection(const Parts& parts, bool coded, const B* x, int cols, int n,
                       cudaStream_t stream) {
    const std::size_t staged = std::size_t(n) * cols * sizeof(B);
    if (n <= 4 && staged <= kStagedBytes) {
        launch_projection<Mxfp8, true>(parts, coded, x, cols, n, staged, stream);
    } else {
        launch_projection<Mxfp8, false>(parts, coded, x, cols, n, 0, stream);
    }
}

// MXFP8 values as BF16 words, eight a thread (exact: the converter stores no value outside BF16's).
__global__ void __launch_bounds__(256)
    mxfp8_words(const unsigned char* __restrict__ codes, const unsigned char* __restrict__ scales,
                std::int64_t eights, B* __restrict__ out) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= eights) { return; }
    const uint2 c  = reinterpret_cast<const uint2*>(codes)[i];
    const float s  = __uint_as_float((unsigned(scales[i / 4]) + 8u) << 23);
    unsigned w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 x =
            __half22float2(ops::kv_cache_fp8_code2_to_half2_x2m8((j < 2 ? c.x : c.y) >> 16 * (j & 1)));
        w[j] = pack(x.x * s, x.y * s);
    }
    reinterpret_cast<uint4*>(out)[i] = {w[0], w[1], w[2], w[3]};
}

__global__ void __launch_bounds__(256)
    copy_words(const uint4* __restrict__ src, uint4* __restrict__ dst, std::size_t count) {
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += std::size_t(gridDim.x) * blockDim.x) {
        dst[i] = src[i];
    }
}

__global__ void __launch_bounds__(256)
    pull_words(const uint4* __restrict__ rows, std::size_t words, const int* __restrict__ ids,
               int count, uint4* __restrict__ out, int* __restrict__ local, int first,
               int last) {
    const std::size_t me = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x,
                      step = std::size_t(gridDim.x) * blockDim.x;
    for (std::size_t i = me; i < words; i += step) { out[i] = rows[i]; }
    auto* to = reinterpret_cast<int*>(out + words);
    for (std::size_t i = me; i < std::size_t(count); i += step) {
        const int e = ids[i];
        to[i]       = e;
        if (local) { local[i] = e >= first && e < last ? e - first : -1; }
    }
}

} // namespace

void pull_input(const void* rows, std::size_t bytes, const int* ids, int count, void* out,
                cudaStream_t stream, int* local, int first, int last) {
    const std::size_t words = bytes / 16;
    const unsigned blocks   = unsigned(std::clamp<std::size_t>((words + 255) / 256, 1, 160));
    pull_words<<<blocks, 256, 0, stream>>>(static_cast<const uint4*>(rows), words, ids, count,
                                           static_cast<uint4*>(out), local, first, last);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

template <bool Max = false>
__device__ float reduce(float x) {
    __shared__ float partial[32];
    int tid = threadIdx.x;
    for (int i = 16; i; i >>= 1) {
        float other = __shfl_xor_sync(0xffffffff, x, i);
        x           = Max ? fmaxf(x, other) : x + other;
    }
    if (!(tid & 31)) { partial[tid / 32] = x; }
    __syncthreads();
    x = (tid & 31) < blockDim.x / 32 ? partial[tid & 31] : (Max ? -FLT_MAX : 0.f);
    __syncthreads();
    for (int i = 16; i; i >>= 1) {
        float other = __shfl_xor_sync(0xffffffff, x, i);
        x           = Max ? fmaxf(x, other) : x + other;
    }
    return x;
}

__device__ __forceinline__ float q4_value(const unsigned char* row, int column) {
    const unsigned char* block = row + column / 32 * 18;
    const int j                = column & 31;
    const int code             = (block[2 + (j & 15)] >> (j < 16 ? 0 : 4)) & 15;
    return float(code - 8) * __half2float(*reinterpret_cast<const __half*>(block));
}

// A warp a row.
__global__ void __launch_bounds__(256) screen_norms_kernel(Screen s) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= s.rows) { return; }
    const std::int64_t bytes = std::int64_t(s.cols / kChunk) * ops::detail::kCodedBytes<kChunk>;
    const auto* w = static_cast<const unsigned char*>(s.exact.data) + (s.first + row) * bytes;
    const auto* q = s.q4 + std::int64_t(row) * (s.cols / 32 * 18);
    float off = 0.f, sq = 0.f;
    for (int c = 0; c < s.cols / kChunk; ++c) {
        Columns<Form::Coded> z;
        z.load(w, 0, s.cols, c, lane);
#pragma unroll
        for (int r = 1; r < kWarpRows; ++r) { z.low[r] = z.low[0], z.codes[r] = z.codes[0], z.tail[r] = z.tail[0]; }
        const uint4 v    = z.words(0, lane);
        const float2 p[4] = {pair_of(v.x), pair_of(v.y), pair_of(v.z), pair_of(v.w)};
        for (int j = 0; j < 8; ++j) {
            const float e = j & 1 ? p[j / 2].y : p[j / 2].x, a = q4_value(q, c * kChunk + 8 * lane + j);
            off += (e - a) * (e - a), sq += a * a;
        }
    }
    off = warp_sum(off), sq = warp_sum(sq);
    if (!lane) { s.norms[row] = {sqrtf(off), sqrtf(sq)}; }
}

__device__ __forceinline__ float screen_margin(const Screen& s, int row, int t, float a) {
    // The last term: the approximate product's own rounding to BF16, both ways.
    return 8.f / sqrtf(float(s.cols)) *
               (s.norms[row].x * s.state[screen_tokens + t] +
                s.norms[row].y * s.state[2 * screen_tokens + t]) +
           fabsf(a) * (1.f / 128.f);
}

constexpr float kBinWidth = 0.125f, kBinLow = -64.f;
constexpr int kScreenRows = 2048; // a block's

// One block: each token's norm and the largest rounding its Q8 blocks of 32 can have.
__global__ void __launch_bounds__(256) screen_input_kernel(Screen s, const B* x, int n) {
    for (int t = 0; t < n; ++t) {
        float sq = 0.f, top = 0.f, off = 0.f;
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        for (int c = warp * 32; c < s.cols; c += 256) {
            const float v = __bfloat162float(x[std::int64_t(t) * s.cols + c + lane]);
            sq += v * v;
            top = fabsf(v);
            for (int k = 16; k; k >>= 1) { top = fmaxf(top, __shfl_xor_sync(~0u, top, k)); }
            const float half = top * (0.5f / 127.f);
            off += half * half;
        }
        sq = reduce(sq), off = reduce(off);
        if (threadIdx.x == 0) {
            s.state[screen_tokens + t]     = sqrtf(sq);
            s.state[2 * screen_tokens + t] = sqrtf(off);
        }
    }
}

// The smallest possible values of a block's rows, counted in bins.
__global__ void __launch_bounds__(256) screen_count_kernel(Screen s, int n) {
    __shared__ int bins[screen_bins];
    for (int t = 0; t < n; ++t) {
        for (int i = threadIdx.x; i < screen_bins; i += 256) { bins[i] = 0; }
        __syncthreads();
        for (int i = threadIdx.x; i < kScreenRows; i += 256) {
            const int row = blockIdx.x * kScreenRows + i;
            if (row >= s.rows) { break; }
            const float a  = __bfloat162float(s.approx[std::int64_t(t) * s.rows + row]);
            const float at = floorf((a - screen_margin(s, row, t, a) - kBinLow) / kBinWidth);
            if (at >= 0.f) { atomicAdd(bins + int(fminf(at, screen_bins - 1.f)), 1); }
        }
        __syncthreads();
        for (int i = threadIdx.x; i < screen_bins; i += 256) {
            if (bins[i]) { atomicAdd(s.bins + t * screen_bins + i, bins[i]); }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) screen_threshold_kernel(Screen s, int n) {
    static_assert(screen_bins % 256 == 0);
    __shared__ int bins[screen_bins], sums[screen_bins / 32];
    for (int t = 0; t < n; ++t) {
        for (int i = threadIdx.x; i < screen_bins; i += 256) {
            bins[i]                         = s.bins[t * screen_bins + i];
            s.bins[t * screen_bins + i] = 0;
        }
        __syncthreads();
        // The sums of 32 bins, so that one thread walks a few words instead of every bin.
        for (int g = threadIdx.x >> 5; g < screen_bins / 32; g += 8) {
            int sum = bins[g * 32 + (threadIdx.x & 31)];
            for (int k = 16; k; k >>= 1) { sum += __shfl_xor_sync(~0u, sum, k); }
            if (!(threadIdx.x & 31)) { sums[g] = sum; }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int g = screen_bins / 32 - 1, seen = 0;
            while (g >= 0 && seen + sums[g] < screen_top) { seen += sums[g--]; }
            int i = g * 32 + 31;
            for (; i >= 0; --i) {
                seen += bins[i];
                if (seen >= screen_top) { break; }
            }
            s.state[t] = *s.full || i < 0 ? -INFINITY : kBinLow + float(i) * kBinWidth;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { s.list[0] = s.list[1] = 0; }
}

// Every row's approximate product to its place, and the list of the rows that need the exact one.
__global__ void __launch_bounds__(256) screen_list_kernel(Screen s, B* logits, int n) {
    float least[screen_tokens];
    for (int t = 0; t < n; ++t) {
        least[t] = s.other ? fmaxf(s.state[t], s.other[t]) : s.state[t];
    }
    for (int i = threadIdx.x; i < kScreenRows; i += 256) {
        const int row = blockIdx.x * kScreenRows + i;
        if (row >= s.rows) { return; }
        bool takes = false;
        for (int t = 0; t < n; ++t) {
            const B word  = s.approx[std::int64_t(t) * s.rows + row];
            const float a = __bfloat162float(word);
            logits[std::int64_t(t) * s.vocab + s.first + row] = word;
            takes |= !(a + screen_margin(s, row, t, a) < least[t]);
        }
        if (takes) { s.list[2 + atomicAdd(s.list, 1)] = row; }
    }
}

// project_rows()'s sums of the listed rows, a warp a row: the same terms in the same order.
template <int N>
__global__ void __launch_bounds__(128) screen_exact_kernel(Screen s, const B* __restrict__ x, B* logits) {
    extern __shared__ uint4 staged[];
    const auto* in = reinterpret_cast<const uint4*>(x);
    for (int i = int(threadIdx.x); i < N * s.cols / 8; i += 128) { staged[i] = in[i]; }
    __syncthreads();
    const int lane = threadIdx.x & 31, chunks = s.cols / kChunk, count = s.list[0];
    const std::int64_t bytes = std::int64_t(chunks) * ops::detail::kCodedBytes<kChunk>;
    for (;;) {
        int i = lane ? 0 : atomicAdd(s.list + 1, 1);
        i     = __shfl_sync(~0u, i, 0);
        if (i >= count) { return; }
        const int row = s.first + s.list[2 + i];
        const auto* w = static_cast<const unsigned char*>(s.exact.data) + row * bytes;
        float sum[N]  = {};
        struct Eight {
            uint2 low;
            unsigned codes;
            uint4 tail;
        };
        const auto load = [&](Eight& z, int c) {
            if (c >= chunks) { return; }
            const auto* p = w + std::int64_t(c) * ops::detail::kCodedBytes<kChunk>;
            z.low         = *reinterpret_cast<const uint2*>(p + 8 * lane);
            z.codes       = *reinterpret_cast<const unsigned*>(p + kChunk + 4 * lane);
            z.tail        = *reinterpret_cast<const uint4*>(p + kChunk / 2 * 3);
        };
        Eight a, b;
        load(a, 0), load(b, 1);
        for (int c = 0; c < chunks; ++c) {
            Columns<Form::Coded> z;
#pragma unroll
            for (int r = 0; r < kWarpRows; ++r) { z.low[r] = a.low, z.codes[r] = a.codes, z.tail[r] = a.tail; }
            a = b;
            load(b, c + 2);
            const uint4 v = z.words(0, lane);
            const float2 p = pair_of(v.x), q = pair_of(v.y), d = pair_of(v.z), e = pair_of(v.w);
#pragma unroll
            for (int t = 0; t < N; ++t) {
                const uint4 y = staged[t * (s.cols / 8) + 32 * c + lane];
                const float2 g = pair_of(y.x), h = pair_of(y.y), k = pair_of(y.z), u = pair_of(y.w);
                float f = sum[t];
                f = fmaf(p.x, g.x, f), f = fmaf(p.y, g.y, f);
                f = fmaf(q.x, h.x, f), f = fmaf(q.y, h.y, f);
                f = fmaf(d.x, k.x, f), f = fmaf(d.y, k.y, f);
                f = fmaf(e.x, u.x, f), f = fmaf(e.y, u.y, f);
                sum[t] = f;
            }
        }
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const float z = warp_sum(sum[t]);
            if (!lane) { logits[std::int64_t(t) * s.vocab + row] = __float2bfloat16_rn(z); }
        }
    }
}

} // namespace

void screen_norms(const Screen& s, cudaStream_t stream) {
    screen_norms_kernel<<<(s.rows + 7) / 8, 256, 0, stream>>>(s);
    CUDA_CHECK(cudaGetLastError());
}

void screen_bounds(const Screen& s, const B* x, int n, cudaStream_t stream) {
    const int blocks = (s.rows + kScreenRows - 1) / kScreenRows;
    screen_input_kernel<<<1, 256, 0, stream>>>(s, x, n);
    screen_count_kernel<<<blocks, 256, 0, stream>>>(s, n);
    screen_threshold_kernel<<<1, 256, 0, stream>>>(s, n);
    CUDA_CHECK(cudaGetLastError());
}

void screen(const Screen& s, const B* x, B* logits, int n, cudaStream_t stream) {
    const int blocks = (s.rows + kScreenRows - 1) / kScreenRows;
    screen_list_kernel<<<blocks, 256, 0, stream>>>(s, logits, n);
    const auto exact = [&](auto count) {
        constexpr int N = decltype(count)::value;
        screen_exact_kernel<N><<<240, 128, std::size_t(N) * s.cols * sizeof(B), stream>>>(s, x, logits);
    };
    switch (n) {
    case 1: exact(std::integral_constant<int, 1>{}); break;
    case 2: exact(std::integral_constant<int, 2>{}); break;
    case 3: exact(std::integral_constant<int, 3>{}); break;
    case 4: exact(std::integral_constant<int, 4>{}); break;
    default: throw std::logic_error("Mistral 5: a screened head's tokens");
    }
    CUDA_CHECK(cudaGetLastError());
}

namespace {
struct Ints {
    int at[8];
};
__global__ void set_ints_kernel(int* a, Ints u, int m, int* b, Ints v, int n) {
    const int i = int(threadIdx.x);
    if (i < m) { a[i] = u.at[i]; }
    if (i < n) { b[i] = v.at[i]; }
}
} // namespace

void set_ints(int* a, const int* first, int m, int* b, const int* second, int n, cudaStream_t stream) {
    if (m < 0 || m > 8 || n < 0 || n > 8) { throw std::logic_error("Mistral 5: set_ints"); }
    Ints u{}, v{};
    std::copy_n(first, m, u.at);
    std::copy_n(second, n, v.at);
    set_ints_kernel<<<1, 32, 0, stream>>>(a, u, m, b, v, n);
    CUDA_CHECK(cudaGetLastError());
}

void copy_peer(const void* src, void* dst, std::size_t bytes, cudaStream_t stream) {
    const std::size_t count = bytes / 16;
    const unsigned blocks   = unsigned(std::min<std::size_t>((count + 255) / 256, 8));
    copy_words<<<blocks ? blocks : 1, 256, 0, stream>>>(static_cast<const uint4*>(src),
                                                        static_cast<uint4*>(dst), count);
    CUDA_CHECK(cudaGetLastError());
}

void project(const Projection* list, int count, const B* x, int cols, int n, cudaStream_t stream) {
    if (count < 1 || count > projection_parts || n < 1 || n > projection_tokens || cols % kChunk) {
        throw std::logic_error("Mistral 5 projections: invalid shape");
    }
    Parts parts;
    parts.count = count;
    bool coded  = false, mxfp8 = false;
    for (int i = 0; i < count; ++i) {
        parts.at[i] = list[i];
        coded |= list[i].weights.coded;
        mxfp8 |= list[i].weights.scales != nullptr;
    }
    bool all_mxfp8 = !coded;
    for (int i = 0; i < count; ++i) { all_mxfp8 &= list[i].weights.scales != nullptr; }
    static const bool off = getenv("PJ_OFF") != nullptr;
    bool all_coded = true;
    for (int i = 0; i < count; ++i) { all_coded &= list[i].weights.coded; }
    static const bool coff = getenv("PJC_OFF") != nullptr;
    static const int  cn2  = [] { const char* e = getenv("PJC_N2"); return e ? atoi(e) : 2; }();
    if (all_coded && !coff && n > 1 && n <= 4) {
        if (n == 2 && cn2 == 2) {
            launch_coded<2>(parts, x, cols, n, stream);
        } else if (n <= 4) {
            launch_coded<4>(parts, x, cols, n, stream);
        } else {
            launch_coded<8>(parts, x, cols, n, stream);
        }
    } else if (all_mxfp8 && !off && n > 1) {
        if (n == 2) {
            launch_mxfp8<2>(parts, x, cols, n, stream);
        } else if (n <= 4) {
            launch_mxfp8<4>(parts, x, cols, n, stream);
        } else {
            launch_mxfp8<8>(parts, x, cols, n, stream);
        }
    } else if (mxfp8) {
        launch_projection<true>(parts, coded, x, cols, n, stream);
    } else {
        launch_projection<false>(parts, coded, x, cols, n, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

void decode(const Matrix& matrix, int first, int rows, int cols, B* out, cudaStream_t stream) {
    const auto* codes =
        static_cast<const unsigned char*>(matrix.data) + matrix_bytes(matrix, first, cols);
    const std::int64_t values = std::int64_t(rows) * cols;
    if (matrix.coded) {
        ops::detail::launch_coded_decode(kChunk, codes, values, out, stream);
        return;
    }
    if (!matrix.scales || cols % 32) { throw std::logic_error("Mistral 5: no encoded matrix"); }
    const auto eights = values / 8;
    mxfp8_words<<<unsigned((eights + 255) / 256), 256, 0, stream>>>(
        codes, static_cast<const unsigned char*>(matrix.scales) + std::int64_t(first) * cols / 32,
        eights, out);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

// ggml's Q8_0 rounding, a warp a 32-value block: the block's largest magnitude over 127 as the
// binary16 scale, each value times the FP32 scale's reciprocal rounded half away from zero.
__global__ void round_q8_0_kernel(const B* x, std::int64_t blocks, unsigned char* out) {
    const std::int64_t block = (std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (block >= blocks) { return; }
    const int lane = int(threadIdx.x % 32);
    const float v  = __bfloat162float(x[block * 32 + lane]);
    float most     = fabsf(v);
    for (int o = 16; o; o /= 2) { most = fmaxf(most, __shfl_xor_sync(~0U, most, o)); }
    const float d   = most / 127.F;
    const float inv = d != 0.F ? 1.F / d : 0.F;
    unsigned char* q = out + block * 34;
    if (lane == 0) { *reinterpret_cast<__half*>(q) = __float2half_rn(d); }
    reinterpret_cast<signed char*>(q + 2)[lane] = static_cast<signed char>(roundf(v * inv));
}

} // namespace

void round_q8_0(const B* x, std::int64_t values, void* out, cudaStream_t stream) {
    const std::int64_t blocks = values / 32;
    if (values % 32 || blocks == 0) {
        throw std::logic_error("Mistral 5: Q8_0 rows need whole 32-value blocks");
    }
    round_q8_0_kernel<<<unsigned((blocks + 7) / 8), 256, 0, stream>>>(
        x, blocks, static_cast<unsigned char*>(out));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::mistral5::kernels
