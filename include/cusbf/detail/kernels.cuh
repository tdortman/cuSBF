#pragma once

#include <cuda/__cmath/ceil_div.h>
#include <cuda_runtime.h>

#include <cstdint>

#include <cusbf/config.cuh>
#include <cusbf/detail/dense_packed.cuh>
#include <cusbf/detail/filter_common.cuh>
#include <cusbf/detail/filter_impl.cuh>
#include <cusbf/detail/sequence_kmer.cuh>
#include <cusbf/filter_ref.cuh>

namespace cusbf::detail {

/// @brief Maximum @c uint64_t words loaded for a dense-packed insert block tile.
template <typename Config>
[[nodiscard]] constexpr uint64_t dense_packed_insert_word_tile_capacity() {
    constexpr uint64_t tile_symbols = Config::cudaBlockSize * kInsertSequenceStride + Config::k - 1;
    return cuda::ceil_div(tile_symbols, dense_packed_symbols_per_word<Config>());
}

/// @brief Maximum @c uint64_t words loaded for a dense-packed query block tile.
template <typename Config>
[[nodiscard]] constexpr uint64_t dense_packed_query_word_tile_capacity() {
    constexpr uint64_t tile_symbols =
        Config::cudaBlockSize * kContainsSequenceStride + Config::k - 1;
    return cuda::ceil_div(tile_symbols, dense_packed_symbols_per_word<Config>());
}

/**
 * @brief Shared query path after a block symbol tile has been prepared.
 *
 * Used by both byte-sequence and dense-packed symbol kernels.
 */
template <typename Config, uint32_t k_stride>
__device__ __forceinline__ void contains_kmers_from_symbol_tile(
    const uint8_t* sequence_tile,
    uint64_t block_start_kmer,
    uint64_t block_kmers,
    bool block_all_valid,
    const filter_block<Config>* shards,
    uint64_t num_shards,
    uint8_t* output
) {
    const uint64_t thread_offset = static_cast<uint64_t>(threadIdx.x) * k_stride;
    if (thread_offset >= block_kmers) {
        return;
    }

    const uint32_t kmer_valid_mask = build_stride_kmer_valid_mask<k_stride, Config>(
        thread_offset, block_kmers, block_all_valid, sequence_tile
    );

    uint64_t kmers[k_stride];
    pack_consecutive_kmers_from_tile<Config, k_stride>(sequence_tile, thread_offset, kmers);
    uint64_t minimizer_hashes[k_stride];
    consecutive_kmer_minimizer_hashes<Config, k_stride>(kmers, minimizer_hashes);
    uint64_t smer_hashes[Config::findereSpan + k_stride - 1];
    consecutive_kmer_smer_hashes<Config, k_stride>(kmers, smer_hashes);

    _Pragma("unroll")
    for (uint32_t s = 0; s < k_stride; ++s) {
        const uint64_t local_idx = thread_offset + s;
        if (local_idx >= block_kmers) {
            break;
        }

        const uint64_t kmer_index = block_start_kmer + local_idx;
        if (!(kmer_valid_mask & (1u << s))) {
            output[kmer_index] = 0;
            continue;
        }

        const uint64_t shard_idx = filter_ref<Config>::shard_index(minimizer_hashes[s], num_shards);
        uint64_t w[4];
        load_shard_words4<Config>(shards, shard_idx, w);

        output[kmer_index] =
            filter_ref<Config>::sectorized_contains_smer_hashes(smer_hashes + s, w);
    }
}

/// @brief ORs the Bloom masks of the k-mer whose findere s-mer hashes start at @p smer_hashes.
template <typename Config>
__device__ __forceinline__ void add_kmer_word_masks(const uint64_t* smer_hashes, uint64_t* masks) {
    _Pragma("unroll")
    for (uint32_t offset = 0; offset < Config::findereSpan; ++offset) {
        filter_block<Config>::sectorizedHashToMasks(
            smer_hashes[offset], masks[0], masks[1], masks[2], masks[3]
        );
    }
}

/**
 * @brief Shared insert path after a block symbol tile has been prepared.
 *
 * Each thread inserts @p k_stride consecutive k-mers and ORs same-shard neighbours
 * into one run. Runs that cross a lane boundary are merged across the warp, so each
 * run of consecutive same-shard k-mers in a warp costs one group of atomics.
 * Used by both byte-sequence and dense-packed symbol kernels.
 */
template <typename Config, uint32_t k_stride>
__device__ __forceinline__ void insert_kmers_from_symbol_tile(
    const uint8_t* sequence_tile,
    uint64_t block_kmers,
    bool block_all_valid,
    filter_block<Config>* shards,
    uint64_t num_shards
) {
    constexpr uint32_t full_warp = 0xFFFFFFFFu;
    const filter_ref<Config> ref;

    // Lanes past the block's k-mers keep empty masks but still join the warp collectives.
    const uint64_t thread_offset = static_cast<uint64_t>(threadIdx.x) * k_stride;
    const uint32_t kmer_valid_mask = build_stride_kmer_valid_mask<k_stride, Config>(
        thread_offset, block_kmers, block_all_valid, sequence_tile
    );

    uint64_t kmers[k_stride];
    pack_consecutive_kmers_from_tile<Config, k_stride>(sequence_tile, thread_offset, kmers);
    uint64_t minimizer_hashes[k_stride];
    consecutive_kmer_minimizer_hashes<Config, k_stride>(kmers, minimizer_hashes);
    uint64_t smer_hashes[Config::findereSpan + k_stride - 1];
    consecutive_kmer_smer_hashes<Config, k_stride>(kmers, smer_hashes);

    // The first run may continue the previous lane's last run and the last run the next
    // lane's first run. Runs strictly inside the thread are applied here.
    uint64_t run_shard = filter_ref<Config>::shard_index(minimizer_hashes[0], num_shards);
    uint64_t run[4] = {};
    if (kmer_valid_mask & 1u) {
        add_kmer_word_masks<Config>(smer_hashes, run);
    }
    bool single_run = true;
    uint64_t first_shard = run_shard;
    uint64_t first[4] = {};
    _Pragma("unroll")
    for (uint32_t s = 1; s < k_stride; ++s) {
        const uint64_t shard = filter_ref<Config>::shard_index(minimizer_hashes[s], num_shards);
        if (shard != run_shard) {
            if (single_run) {
                single_run = false;
                _Pragma("unroll")
                for (uint32_t w = 0; w < 4; ++w) {
                    first[w] = run[w];
                }
            } else {
                ref.apply_word_masks(shards[run_shard], run[0], run[1], run[2], run[3]);
            }
            run_shard = shard;
            _Pragma("unroll")
            for (uint32_t w = 0; w < 4; ++w) {
                run[w] = 0;
            }
        }
        if (kmer_valid_mask & (1u << s)) {
            add_kmer_word_masks<Config>(smer_hashes + s, run);
        }
    }

    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t prev_run_shard = __shfl_up_sync(full_warp, run_shard, 1);
    const bool joins_prev = lane > 0 && prev_run_shard == first_shard;

    // A lane with several runs hands a joining first run to the previous lane's last run.
    const bool hands_back = joins_prev && !single_run;
    const bool next_hands_back = __shfl_down_sync(full_warp, hands_back, 1) && lane < 31;
    _Pragma("unroll")
    for (uint32_t w = 0; w < 4; ++w) {
        const uint64_t next_first = __shfl_down_sync(full_warp, first[w], 1);
        if (next_hands_back) {
            run[w] |= next_first;
        }
    }
    if (!single_run && !joins_prev) {
        ref.apply_word_masks(shards[first_shard], first[0], first[1], first[2], first[3]);
    }

    // A single-run lane that joins the previous lane extends its segment of last runs.
    // Each segment head ORs in the runs up to its segment end with a shuffle suffix scan.
    const bool segment_head = !(single_run && joins_prev);
    const uint32_t later_heads =
        __ballot_sync(full_warp, segment_head) & ~(full_warp >> (31u - lane));
    const uint32_t segment_end = later_heads != 0 ? __ffs(later_heads) - 2 : 31u;
    const uint32_t max_segment_lanes =
        __reduce_max_sync(full_warp, segment_head ? segment_end - lane + 1 : 0u);
    for (uint32_t offset = 1; offset < max_segment_lanes; offset *= 2) {
        _Pragma("unroll")
        for (uint32_t w = 0; w < 4; ++w) {
            const uint64_t later = __shfl_down_sync(full_warp, run[w], offset);
            if (lane + offset <= segment_end) {
                run[w] |= later;
            }
        }
    }
    if (segment_head) {
        ref.apply_word_masks(shards[run_shard], run[0], run[1], run[2], run[3]);
    }
}

/**
 * @brief Query kernel: one byte per k-mer (1 = present, 0 = absent or invalid).
 *
 * Threads stride @c kContainsSequenceStride k-mers and each lane loads its own shard.
 */
template <typename Config>
__global__ __launch_bounds__(Config::cudaBlockSize, 5) void contains_sequence_kmers_kernel(
    const char* sequence,
    uint64_t num_kmers,
    const filter_block<Config>* shards,
    uint64_t num_shards,
    uint8_t* output
) {
    constexpr uint32_t k_stride = kContainsSequenceStride;
    constexpr uint64_t sequence_tile_bases = Config::cudaBlockSize * k_stride + Config::k - 1;

    __shared__ uint8_t sequence_tile[sequence_tile_bases];

    const uint64_t block_start_kmer =
        static_cast<uint64_t>(blockIdx.x) * Config::cudaBlockSize * k_stride;
    if (block_start_kmer >= num_kmers) {
        return;
    }

    const uint64_t block_kmers =
        min(Config::cudaBlockSize * k_stride, num_kmers - block_start_kmer);

    const bool block_all_valid = prepare_sequence_hash_tiles<Config>(
        sequence, block_start_kmer, block_kmers, sequence_tile
    );

    contains_kmers_from_symbol_tile<Config, k_stride>(
        sequence_tile,
        block_start_kmer,
        block_kmers,
        block_all_valid,
        shards,
        num_shards,
        output
    );
}

/**
 * @brief Insert kernel: sectorized Bloom updates grouped by minimizer shard.
 *
 * Threads stride @c kInsertSequenceStride k-mers, consecutive k-mers targeting the same
 * shard in a warp share one group of atomics.
 */
template <typename Config>
__global__ void insert_sequence_kmers_kernel(
    const char* sequence,
    uint64_t num_kmers,
    filter_block<Config>* shards,
    uint64_t num_shards
) {
    constexpr uint32_t k_stride = kInsertSequenceStride;
    constexpr uint64_t sequence_tile_bases = Config::cudaBlockSize * k_stride + Config::k - 1;

    __shared__ uint8_t sequence_tile[sequence_tile_bases];

    const uint64_t block_start_kmer =
        static_cast<uint64_t>(blockIdx.x) * Config::cudaBlockSize * k_stride;
    if (block_start_kmer >= num_kmers) {
        return;
    }

    const uint64_t block_kmers =
        min(Config::cudaBlockSize * k_stride, num_kmers - block_start_kmer);

    const bool block_all_valid =
        prepare_sequence_hash_tiles<Config>(sequence, block_start_kmer, block_kmers, sequence_tile);

    insert_kmers_from_symbol_tile<Config, k_stride>(
        sequence_tile, block_kmers, block_all_valid, shards, num_shards
    );
}

/**
 * @brief Query kernel for a dense packed symbol buffer (@ref DensePackedKmerInput).
 */
template <typename Config>
__global__ __launch_bounds__(Config::cudaBlockSize, 5) void contains_dense_packed_kmers_kernel(
    const uint64_t* words,
    uint64_t num_kmers,
    const filter_block<Config>* shards,
    uint64_t num_shards,
    uint8_t* output
) {
    constexpr uint32_t k_stride = kContainsSequenceStride;
    constexpr uint64_t sequence_tile_bases = Config::cudaBlockSize * k_stride + Config::k - 1;
    constexpr uint64_t word_tile_capacity = dense_packed_query_word_tile_capacity<Config>();

    __shared__ uint64_t word_tile[word_tile_capacity];
    __shared__ uint8_t sequence_tile[sequence_tile_bases];

    const uint64_t block_start_kmer =
        static_cast<uint64_t>(blockIdx.x) * Config::cudaBlockSize * k_stride;
    if (block_start_kmer >= num_kmers) {
        return;
    }

    const uint64_t block_kmers =
        min(Config::cudaBlockSize * k_stride, num_kmers - block_start_kmer);

    const bool block_all_valid = prepare_dense_packed_tiles<Config>(
        words, block_start_kmer, block_kmers, word_tile, sequence_tile
    );

    contains_kmers_from_symbol_tile<Config, k_stride>(
        sequence_tile,
        block_start_kmer,
        block_kmers,
        block_all_valid,
        shards,
        num_shards,
        output
    );
}

/**
 * @brief Insert kernel for a dense packed symbol buffer (@ref DensePackedKmerInput).
 */
template <typename Config>
__global__ void insert_dense_packed_kmers_kernel(
    const uint64_t* words,
    uint64_t num_kmers,
    filter_block<Config>* shards,
    uint64_t num_shards
) {
    constexpr uint32_t k_stride = kInsertSequenceStride;
    constexpr uint64_t sequence_tile_bases = Config::cudaBlockSize * k_stride + Config::k - 1;
    constexpr uint64_t word_tile_capacity = dense_packed_insert_word_tile_capacity<Config>();

    __shared__ uint64_t word_tile[word_tile_capacity];
    __shared__ uint8_t sequence_tile[sequence_tile_bases];

    const uint64_t block_start_kmer =
        static_cast<uint64_t>(blockIdx.x) * Config::cudaBlockSize * k_stride;
    if (block_start_kmer >= num_kmers) {
        return;
    }

    const uint64_t block_kmers =
        min(Config::cudaBlockSize * k_stride, num_kmers - block_start_kmer);

    const bool block_all_valid = prepare_dense_packed_tiles<Config>(
        words, block_start_kmer, block_kmers, word_tile, sequence_tile
    );

    insert_kmers_from_symbol_tile<Config, k_stride>(
        sequence_tile, block_kmers, block_all_valid, shards, num_shards
    );
}

}  // namespace cusbf::detail
