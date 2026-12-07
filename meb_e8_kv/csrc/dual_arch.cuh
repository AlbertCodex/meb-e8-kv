// MEB-E8-KV — Unified Dual-Arch CUDA Header (sm_75 Tesla T4 + sm_80/89 L4/4090 + sm_90 H100/H200)
// Guarantees:
//   1. Exact 0-bit-error IEEE-754 RTNE FP32 <-> BF16 conversion on sm_75 (hardware on sm_80+)
//   2. Zero-shuffle 32-lane register bijection for INT8 Tensor Core MMA:
//        sm_80+: 1x mma.sync.aligned.m16n8k32.row.col.s32.{s8|u8}.s8.s32
//        sm_75 : 4x mma.sync.aligned.m8n8k16.row.col.s32.{s8|u8}.s8.s32
//   3. Portable cp.async (sm_80+) vs __ldg int4 (sm_75) and branchless ternary reg unpackers.
#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  #include <cuda_bf16.h>
#endif
#include <cstdint>

namespace meb_e8_dual {

// ---------------------------------------------------------------------------
// 1. EXACT IEEE-754 RTNE BF16 <-> FP32 (HW on sm_80+, 4-insn SW on sm_75)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float bf16_u16_to_f32(uint16_t b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b));
#else
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
#endif
}

__device__ __forceinline__ uint16_t f32_to_bf16_u16(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat16 h = __float2bfloat16_rn(x);
    return *reinterpret_cast<const uint16_t*>(&h);
#else
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
#endif
}

__device__ __forceinline__ float2 bf162_u32_to_f32x2(uint32_t packed_bf162) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed_bf162));
#else
    return make_float2(
        __uint_as_float((packed_bf162 & 0xFFFFu) << 16),
        __uint_as_float(packed_bf162 & 0xFFFF0000u)
    );
#endif
}

__device__ __forceinline__ uint32_t f32x2_to_bf162_u32(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162 h2 = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h2);
#else
    uint32_t lo = static_cast<uint32_t>(f32_to_bf16_u16(a));
    uint32_t hi = static_cast<uint32_t>(f32_to_bf16_u16(b));
    return lo | (hi << 16);
#endif
}

// ---------------------------------------------------------------------------
// 2. ASYNC GLOBAL -> SMEM COPY (cp.async on sm_80+, __ldg int4 on sm_75)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void cp_async_16B(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_src));
#else
    *reinterpret_cast<int4*>(smem_dst) = __ldg(reinterpret_cast<const int4*>(gmem_src));
#endif
}

__device__ __forceinline__ void cp_async_commit_and_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n cp.async.wait_group 0;\n" ::: "memory");
#endif
    __syncthreads();
}

// ---------------------------------------------------------------------------
// 3. UNIFIED INT8 TENSOR CORE MMA (EXACT 32-LANE REGISTER BIJECTION!)
//    sm_80+: 1x mma.sync.aligned.m16n8k32.row.col.s32.{s8|u8}.s8.s32
//    sm_75 : 4x mma.sync.aligned.m8n8k16.row.col.s32.{s8|u8}.s8.s32
//    Zero register shuffles, exact 0-error INT32 identity across both archs!
// ---------------------------------------------------------------------------
template <bool UNSIGNED_A>
__device__ __forceinline__ void mma_m16n8k32_i8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t  c0, int32_t  c1, int32_t  c2, int32_t  c3
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if constexpr (UNSIGNED_A) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
            : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "r"(c0), "r"(c1), "r"(c2), "r"(c3));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
            : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "r"(c0), "r"(c1), "r"(c2), "r"(c3));
    }
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    if constexpr (UNSIGNED_A) {
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n"
                     : "=r"(d0), "=r"(d1) : "r"(a0), "r"(b0), "r"(c0), "r"(c1));
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n"
                     : "=r"(d0), "=r"(d1) : "r"(a2), "r"(b1), "r"(d0), "r"(d1));
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n"
                     : "=r"(d2), "=r"(d3) : "r"(a1), "r"(b0), "r"(c2), "r"(c3));
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n"
                     : "=r"(d2), "=r"(d3) : "r"(a3), "r"(b1), "r"(d2), "r"(d3));
    } else {
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n"
                     : "=r"(d0), "=r"(d1) : "r"(a0), "r"(b0), "r"(c0), "r"(c1));
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n"
                     : "=r"(d0), "=r"(d1) : "r"(a2), "r"(b1), "r"(d0), "r"(d1));
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n"
                     : "=r"(d2), "=r"(d3) : "r"(a1), "r"(b0), "r"(c2), "r"(c3));
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n"
                     : "=r"(d2), "=r"(d3) : "r"(a3), "r"(b1), "r"(d2), "r"(d3));
    }
#endif
}

// ---------------------------------------------------------------------------
// 4. BRANCHLESS REGISTER UNPACKERS (ZERO SMEM, ZERO BANK CONFLICTS)
// ---------------------------------------------------------------------------
// 2-bit interleaved offset-unsigned u = w + 1 in {0,1,2}: 16 weights -> 4 MMA regs in 7 ALU ops
__device__ __forceinline__ void unpack_16tern_u8_mma(
    uint32_t w32, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    a0 =  w32        & 0x03030303u;
    a1 = (w32 >> 2)  & 0x03030303u;
    a2 = (w32 >> 4)  & 0x03030303u;
    a3 = (w32 >> 6)  & 0x03030303u;
}

}  // namespace meb_e8_dual
