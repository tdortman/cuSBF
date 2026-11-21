#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include <cusbf/config.cuh>
#include <cusbf/detail/filter_common.cuh>
#include <cusbf/detail/filter_impl.cuh>
#include <cusbf/filter_ref.cuh>

namespace cusbf::detail {

/**
 * Region-grouped inserts for filters much larger than L2.
 *
 * A direct insert applies each run of same-shard k-mers with atomics on a random shard,
 * so every run pays a DRAM read-modify-write. The region path instead appends one
 * @ref region_record per run to a fixed-capacity bucket keyed by the high bits of the
 * shard index (the scatter pass), then applies each bucket while its 1 MiB slice of the
 * filter is resident in L2 (@ref apply_region_records_kernel). Runs that hit the same
 * shard within a batch then merge in L2, and the apply pass issues one L2 request per
 * run instead of four.
 */

/// @brief log2 of the shards per region: 2^15 shards of 32 B make a 1 MiB region.
inline constexpr uint32_t kRegionShardBits = 15;

/// @brief Blocks that apply one region, launched in region order so few regions are live.
inline constexpr uint32_t kRegionApplyBlocks = 128;

/// @brief Threads per block of @ref apply_region_records_kernel.
inline constexpr uint32_t kRegionApplyBlockSize = 256;

/// @brief Masks of one run of same-shard k-mers, queued for its region.
struct region_record {
    uint64_t shard;
    uint64_t words[4];
};

/// @brief Applies a run's word masks to its shard immediately.
template <typename Config>
struct direct_run_sink {
    filter_block<Config>* shards;

    __device__ __forceinline__ void operator()(uint64_t shard, const uint64_t* masks) const {
        filter_ref<Config>{}.apply_word_masks(
            shards[shard], masks[0], masks[1], masks[2], masks[3]
        );
    }
};

/**
 * @brief Queues a run's word masks in its region bucket.
 *
 * A run whose bucket is full is applied directly, so overflow costs speed, never bits.
 */
template <typename Config>
struct region_run_sink {
    filter_block<Config>* shards;
    region_record* records;
    uint32_t* region_counts;
    uint32_t region_capacity;

    __device__ __forceinline__ void operator()(uint64_t shard, const uint64_t* masks) const {
        if ((masks[0] | masks[1] | masks[2] | masks[3]) == 0) {
            return;
        }
        const uint64_t region = shard >> kRegionShardBits;
        const uint32_t slot = atomicAdd(&region_counts[region], 1u);
        if (slot >= region_capacity) {
            direct_run_sink<Config>{shards}(shard, masks);
            return;
        }
        region_record& record = records[region * region_capacity + slot];
        record.shard = shard;
        _Pragma("unroll")
        for (uint32_t w = 0; w < 4; ++w) {
            record.words[w] = masks[w];
        }
    }
};

/**
 * @brief Applies queued region records, @ref kRegionApplyBlocks blocks per region.
 *
 * Four lanes share a record and each ORs one shard word, so one warp instruction updates
 * eight whole shards.
 */
template <typename Config>
__global__ __launch_bounds__(kRegionApplyBlockSize) void apply_region_records_kernel(
    filter_block<Config>* shards,
    const region_record* records,
    const uint32_t* region_counts,
    uint32_t region_capacity
) {
    const uint32_t region = blockIdx.x / kRegionApplyBlocks;
    const uint32_t part = blockIdx.x % kRegionApplyBlocks;
    const uint32_t count = min(region_counts[region], region_capacity);
    const region_record* region_records = records + uint64_t{region} * region_capacity;
    const uint32_t word = threadIdx.x & 3u;
    constexpr uint32_t records_per_step = kRegionApplyBlocks * kRegionApplyBlockSize / 4;
    for (uint32_t i = (part * kRegionApplyBlockSize + threadIdx.x) / 4; i < count;
         i += records_per_step) {
        const uint64_t mask = region_records[i].words[word];
        if (mask != 0) {
            atomicOrWord(&shards[region_records[i].shard].words[word], mask);
        }
    }
}

}  // namespace cusbf::detail
