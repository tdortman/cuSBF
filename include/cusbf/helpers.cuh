#pragma once

#include <cuda_runtime.h>

#include <cuda/std/bit>
#include <cuda/std/concepts>

#include <cstddef>
#include <cstdint>

#include <cusbf/cuda_error.hpp>

namespace cusbf::detail {

#if __CUDA_ARCH__ >= 1000

/**
 * @brief Loads 256 bits from global memory using the non-coherent cache path.
 *
 * This function uses inline PTX for 256-bit vectorized loads.
 * For uint64_t: loads 4 values (v4.u64)
 * For uint32_t: loads 8 values (v8.u32)
 *
 * @note Only available on sm_100+ architectures with PTX 8.8.
 *       Use `__CUDA_ARCH__` >= 1000 guard at call sites.
 *
 * @tparam T Element type (uint32_t or uint64_t)
 * @param ptr Source pointer (must be 32-byte aligned)
 * @param out Output array (4 elements for uint64_t, 8 for uint32_t)
 */
template <typename T>
__device__ __forceinline__ void load256BitGlobalNC(const T* ptr, T* out) {
    static_assert(sizeof(T) == 4 || sizeof(T) == 8, "T must be uint32_t or uint64_t");

    if constexpr (sizeof(T) == 8) {
        asm volatile("ld.global.nc.v4.u64 {%0, %1, %2, %3}, [%4];"
                     : "=l"(out[0]), "=l"(out[1]), "=l"(out[2]), "=l"(out[3])
                     : "l"(ptr));
    } else {
        asm volatile("ld.global.nc.v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                     : "=r"(out[0]),
                       "=r"(out[1]),
                       "=r"(out[2]),
                       "=r"(out[3]),
                       "=r"(out[4]),
                       "=r"(out[5]),
                       "=r"(out[6]),
                       "=r"(out[7])
                     : "l"(ptr));
    }
}

/// @brief Loads four @c uint64_t words via @c ld.global.nc.v4.u64 (sm_100+ only).
__device__ __forceinline__ void load256BitGlobalNC(
    const uint64_t* ptr,
    uint64_t& out0,
    uint64_t& out1,
    uint64_t& out2,
    uint64_t& out3
) {
    asm volatile("ld.global.nc.v4.u64 {%0, %1, %2, %3}, [%4];"
                 : "=l"(out0), "=l"(out1), "=l"(out2), "=l"(out3)
                 : "l"(ptr));
}

/// @brief Coherently loads four @c uint64_t words via @c ld.global.v4.u64 (sm_100+ only).
__device__ __forceinline__ void load256BitGlobal(
    const uint64_t* ptr,
    uint64_t& out0,
    uint64_t& out1,
    uint64_t& out2,
    uint64_t& out3
) {
    asm volatile("ld.global.v4.u64 {%0, %1, %2, %3}, [%4];"
                 : "=l"(out0), "=l"(out1), "=l"(out2), "=l"(out3)
                 : "l"(ptr));
}

#endif

/**
 * @brief Loads 128 bits from global memory using the non-coherent cache path.
 *
 * Uses the `ld.global.nc.v2.u64` instruction for uint64_t
 */
__device__ __forceinline__ void
load128BitGlobalNC(const uint64_t* ptr, uint64_t& out0, uint64_t& out1) {
    asm volatile("ld.global.nc.v2.u64 {%0, %1}, [%2];" : "=l"(out0), "=l"(out1) : "l"(ptr));
}

/// @brief Coherently loads two @c uint64_t words via @c ld.global.v2.u64.
__device__ __forceinline__ void
load128BitGlobal(const uint64_t* ptr, uint64_t& out0, uint64_t& out1) {
    asm volatile("ld.global.v2.u64 {%0, %1}, [%2];" : "=l"(out0), "=l"(out1) : "l"(ptr));
}

/// @brief Non-blocking L2 prefetch of a global memory address (zero register overhead).
__device__ __forceinline__ void prefetchGlobalL2(const void* ptr) {
    asm volatile("prefetch.global.L2 [%0];" : : "l"(ptr));
}

/**
 * @brief OR-reduce a uint64_t across the lanes in a peer mask.
 *
 * On sm_80+ uses __reduce_or_sync, on older architectures falls back
 * to a shuffle-based reduction.
 */
__device__ __forceinline__ uint64_t warpReduceOr(uint32_t peers, uint64_t value) {
#if __CUDA_ARCH__ >= 800
    auto lo = __reduce_or_sync(peers, static_cast<uint32_t>(value));
    auto hi = __reduce_or_sync(peers, static_cast<uint32_t>(value >> 32));
    return (static_cast<uint64_t>(hi) << 32) | lo;
#else
    // Shuffle-based reduction across the lanes set in `peers`.
    uint32_t remaining = peers;
    while (remaining) {
        int src = __ffs(remaining) - 1;
        uint64_t other =
            (static_cast<uint64_t>(__shfl_sync(peers, static_cast<uint32_t>(value >> 32), src))
             << 32) |
            __shfl_sync(peers, static_cast<uint32_t>(value), src);
        value |= other;
        remaining &= remaining - 1;  // clear lowest set bit
    }
    return value;
#endif
}

/**
 * @brief Calculates the maximum occupancy grid size for a kernel.
 *
 * @tparam Kernel Type of the kernel function.
 * @param blockSize Block size (threads per block).
 * @param kernel The kernel function.
 * @param dynamicSMemSize Dynamic shared memory size per block.
 * @return uint64_t The calculated grid size (number of blocks).
 */
template <typename Kernel>
uint64_t maxOccupancyGridSize(int32_t blockSize, Kernel kernel, uint64_t dynamicSMemSize) {
    int device = 0;
    cudaGetDevice(&device);

    int numSM = -1;
    cudaDeviceGetAttribute(&numSM, cudaDevAttrMultiProcessorCount, device);

    int maxActiveBlocksPerSM{};
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &maxActiveBlocksPerSM, kernel, blockSize, dynamicSMemSize
    );

    return maxActiveBlocksPerSM * numSM;
}

}  // namespace cusbf::detail
