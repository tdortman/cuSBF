#pragma once

#include <cuda/__cmath/ceil_div.h>
#include <cuda_runtime.h>

#include <thrust/count.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>

#include <algorithm>
#include <cstdint>

#include <cusbf/config.cuh>
#include <cusbf/detail/query_layout.cuh>
#include <cusbf/device_span.cuh>
#include <cusbf/error.hpp>
#include <cusbf/helpers.cuh>

namespace cusbf::detail {

[[nodiscard]] __device__ __forceinline__ uint32_t sum_u32_bytes(uint32_t w) {
    const uint32_t s = (w & 0x00FF00FFu) + ((w >> 8) & 0x00FF00FFu);
    return (s & 0xFFFFu) + (s >> 16);
}

[[nodiscard]] __device__ __forceinline__ uint32_t sum_u4_bytes(uint4 v) {
    const uint32_t p = (v.x & 0x00FF00FFu) + ((v.x >> 8) & 0x00FF00FFu) + (v.y & 0x00FF00FFu) +
                       ((v.y >> 8) & 0x00FF00FFu) + (v.z & 0x00FF00FFu) +
                       ((v.z >> 8) & 0x00FF00FFu) + (v.w & 0x00FF00FFu) +
                       ((v.w >> 8) & 0x00FF00FFu);
    return (p & 0xFFFFu) + (p >> 16);
}

/// @brief Per-record kernel (one thread per record): sums @c hits[hit_offset ..] using 4-byte
/// loads.
template <typename Config>
__global__ void count_positive_kmers_per_record_kernel(
    const uint8_t* hits,
    const QueryLayoutRecord* records,
    uint64_t* positive_kmers_out,
    uint64_t record_count
) {
    const uint64_t record_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (record_index >= record_count) {
        return;
    }

    const QueryLayoutRecord& record = records[record_index];
    if (record.hit_count == 0) {
        positive_kmers_out[record_index] = 0;
        return;
    }

    const uint8_t* ptr = hits + record.hit_offset;
    const uint64_t count = record.hit_count;
    uint64_t positive = 0;
    uint64_t i = 0;

    // Align to 4 bytes before reading 32-bit words.
    const uintptr_t misalign = reinterpret_cast<uintptr_t>(ptr) & 3u;
    if (misalign != 0u) {
        const uint64_t head = min(count, static_cast<uint64_t>(4u - misalign));
        for (; i < head; ++i) {
            positive += ptr[i];
        }
    }
    const uint64_t words = (count - i) >> 2;
    const auto* wptr = reinterpret_cast<const uint32_t*>(ptr + i);
    for (uint64_t w = 0; w < words; ++w) {
        positive += sum_u32_bytes(wptr[w]);
    }
    i += words << 2;
    for (; i < count; ++i) {
        positive += ptr[i];
    }
    positive_kmers_out[record_index] = positive;
}

/// @brief Block-cooperative per-record hit reduction for long FASTA/FASTQ records.
template <typename Config>
__global__ void count_positive_kmers_long_records_kernel(
    const uint8_t* hits,
    const QueryLayoutRecord* records,
    uint64_t* positive_kmers_out,
    uint64_t record_count,
    uint64_t blocks_per_record
) {
    const uint64_t rec_idx = static_cast<uint64_t>(blockIdx.x) / blocks_per_record;
    const uint64_t blk_in_rec = static_cast<uint64_t>(blockIdx.x) % blocks_per_record;
    if (rec_idx >= record_count) {
        return;
    }

    const QueryLayoutRecord record = records[rec_idx];
    const uint64_t count = record.hit_count;
    if (count == 0) {
        if (blocks_per_record == 1 && threadIdx.x == 0) {
            positive_kmers_out[rec_idx] = 0;
        }
        return;
    }

    const uint8_t* base = hits + record.hit_offset;
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(base);
    const uint64_t align_pad = (16u - (base_addr & 15u)) & 15u;
    const uint64_t head = min(count, align_pad);
    const uint64_t vec_bytes = (count - head) & ~uint64_t{15};
    const uint64_t num_vecs = vec_bytes >> 4;
    const uint64_t tail_start = head + vec_bytes;

    uint64_t local_sum = 0;
    const auto* vptr = reinterpret_cast<const uint4*>(base + head);
    const uint64_t total_threads = blocks_per_record * blockDim.x;
    const uint64_t tid = blk_in_rec * blockDim.x + threadIdx.x;
    for (uint64_t v = tid; v < num_vecs; v += total_threads) {
        local_sum += sum_u4_bytes(vptr[v]);
    }
    if (blk_in_rec == 0) {
        for (uint64_t i = threadIdx.x; i < head; i += blockDim.x) {
            local_sum += base[i];
        }
        for (uint64_t i = tail_start + threadIdx.x; i < count; i += blockDim.x) {
            local_sum += base[i];
        }
    }

    // Warp reduction.
    _Pragma("unroll")
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += __shfl_down_sync(0xFFFFFFFFu, local_sum, offset);
    }

    __shared__ uint64_t warp_sums[8];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    if (lane == 0) {
        warp_sums[warp] = local_sum;
    }
    __syncthreads();

    if (warp == 0) {
        uint64_t block_sum = (lane < (blockDim.x >> 5)) ? warp_sums[lane] : 0ULL;
        _Pragma("unroll")
        for (int offset = 4; offset > 0; offset >>= 1) {
            block_sum += __shfl_down_sync(0xFFFFFFFFu, block_sum, offset);
        }
        if (lane == 0) {
            if (blocks_per_record == 1) {
                positive_kmers_out[rec_idx] = block_sum;
            } else if (block_sum != 0) {
                atomicAdd(
                    reinterpret_cast<unsigned long long*>(&positive_kmers_out[rec_idx]),
                    static_cast<unsigned long long>(block_sum)
                );
            }
        }
    }
}

/// @brief Device-wide count of set bits in a per-k-mer hit buffer.
template <typename Config>
[[nodiscard]] inline uint64_t
count_positive_kmers_total(device_span<const uint8_t> hits, cuda::stream_ref stream) {
    if (hits.empty()) {
        return 0;
    }

    const auto execution = thrust::cuda::par.on(stream.get());
    return static_cast<uint64_t>(thrust::count(
        execution,
        thrust::device_pointer_cast(hits.data()),
        thrust::device_pointer_cast(hits.data()) + hits.size(),
        uint8_t{1}
    ));
}

/**
 * @brief Fills @p positive_kmers_out with per-record positive k-mer counts.
 *
 * Uses a block-cooperative 128-bit vectorized reduction when records are long and few
 * (e.g. chromosome-scale FASTA), and a 32-bit vectorized per-record kernel for large
 * batches of short reads.
 *
 * @p positive_kmers_out must hold at least @p records.size() elements.
 */
template <typename Config>
[[nodiscard]] inline Result<void> count_positive_kmers_per_record(
    device_span<const uint8_t> hits,
    device_span<const QueryLayoutRecord> records,
    device_span<uint64_t> positive_kmers_out,
    cuda::stream_ref stream
) {
    if (records.empty()) {
        return {};
    }
    if (positive_kmers_out.size() < records.size()) {
        return Err(Error::invalid_argument("positive k-mer output buffer is too small"));
    }

    const uint64_t record_count = records.size();
    const uint64_t total_hits = hits.size();
    constexpr uint32_t block_size = 256;

    if (record_count < 4096 && total_hits > record_count * 1024ULL) {
        constexpr uint64_t max_total_blocks = 2048;
        const uint64_t target_per_rec = cuda::ceil_div(total_hits, record_count * 16384ULL);
        const uint64_t blocks_per_record = std::max<uint64_t>(
            1, std::min<uint64_t>(max_total_blocks / record_count, target_per_rec)
        );
        if (blocks_per_record > 1) {
            CUSBF_CUDA_TRY(cudaMemsetAsync(
                positive_kmers_out.data(), 0, record_count * sizeof(uint64_t), stream.get()
            ));
        }
        const uint32_t grid_size = static_cast<uint32_t>(record_count * blocks_per_record);
        count_positive_kmers_long_records_kernel<Config>
            <<<grid_size, block_size, 0, stream.get()>>>(
                hits.data(),
                records.data(),
                positive_kmers_out.data(),
                record_count,
                blocks_per_record
            );
        CUSBF_CUDA_TRY(cudaGetLastError());
        return {};
    }

    const uint32_t grid_size = cuda::ceil_div(record_count, static_cast<uint64_t>(block_size));
    count_positive_kmers_per_record_kernel<Config><<<grid_size, block_size, 0, stream.get()>>>(
        hits.data(), records.data(), positive_kmers_out.data(), record_count
    );
    CUSBF_CUDA_TRY(cudaGetLastError());
    return {};
}

}  // namespace cusbf::detail
