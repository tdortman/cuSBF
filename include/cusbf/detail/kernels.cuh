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

/// @brief True when the loaded words @p w of a wide shard carry its full flag.
template <typename Config>
[[nodiscard]] __device__ __forceinline__ bool shard_words_full(const uint64_t* w) {
    uint64_t flags = 0;
    _Pragma("unroll")
    for (uint32_t i = Config::blockWordCount - 1; i < Config::shardWords;
         i += Config::blockWordCount) {
        flags |= w[i];
    }
    return (flags & filter_block<Config>::fullFlag) != 0;
}

/// @brief Set data bits among the loaded words @p w of a wide shard, flagged full or not.
template <typename Config>
[[nodiscard]] __device__ __forceinline__ int shard_words_popcount(const uint64_t* w) {
    int bits = 0;
    _Pragma("unroll")
    for (uint32_t i = 0; i < Config::shardWords; ++i) {
        const bool flag_word = i % Config::blockWordCount == Config::blockWordCount - 1;
        bits += cuda::std::popcount(flag_word ? (w[i] & ~filter_block<Config>::fullFlag) : w[i]);
    }
    return bits;
}

/// @brief Flags a wide shard full in each of its filter blocks, so a query sees the flag
/// in whichever block it loads.
template <typename Config>
__device__ __forceinline__ void flag_shard_full(uint64_t* words) {
    _Pragma("unroll")
    for (uint32_t i = Config::blockWordCount - 1; i < Config::shardWords;
         i += Config::blockWordCount) {
        atomicOrWord(&words[i], filter_block<Config>::fullFlag);
    }
}

/// @brief Query output sink: one byte per k-mer (1 = present, 0 = absent).
struct ByteQuerySink {
    uint8_t* output;

    __device__ __forceinline__ void emit_primary(
        uint64_t block_start_kmer,
        uint32_t thread_offset,
        uint64_t block_kmers,
        uint32_t k_stride_val,
        uint32_t hit_mask,
        uint32_t open
    ) const {
        uint32_t packed_out = 0;
        _Pragma("unroll")
        for (uint32_t s = 0; s < 4u; ++s) {
            if ((hit_mask & (1u << s)) != 0u) {
                packed_out |= uint32_t{1} << (8u * s);
            }
        }
        if (k_stride_val == 4u && thread_offset + 4u <= block_kmers &&
            (reinterpret_cast<uintptr_t>(output + block_start_kmer) & 3u) == 0u) {
            uint32_t* out32 = reinterpret_cast<uint32_t*>(output + block_start_kmer) + threadIdx.x;
            asm volatile("st.global.cs.u32 [%0], %1;" : : "l"(out32), "r"(packed_out) : "memory");
        } else {
            for (uint32_t s = 0; s < k_stride_val; ++s) {
                const uint64_t local_idx = thread_offset + s;
                if (local_idx >= block_kmers) {
                    break;
                }
                if ((open & (1u << s)) == 0u) {
                    output[block_start_kmer + local_idx] =
                        static_cast<uint8_t>((hit_mask >> s) & 1u);
                }
            }
        }
    }

    __device__ __forceinline__ void emit_spill(uint64_t kmer_index, bool present) const {
        output[kmer_index] = present;
    }

    __device__ __forceinline__ void finalize_block() const {}
};

/// @brief Query output sink: 1 bit per k-mer, LSB-first in @c uint32_t words.
struct BitPackedQuerySink {
    uint32_t* bit_output;
    uint64_t num_kmers;

    __device__ __forceinline__ void emit_primary(
        uint64_t block_start_kmer,
        uint32_t /*thread_offset*/,
        uint64_t /*block_kmers*/,
        uint32_t /*k_stride_val*/,
        uint32_t hit_mask,
        uint32_t /*open*/
    ) const {
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t group = lane >> 3;
        const uint32_t shift = (lane & 7u) * 4u;
        uint32_t word = (hit_mask & 0xFu) << shift;
#if __CUDA_ARCH__ >= 800
        word = __reduce_or_sync(0xFFu << (group * 8u), word);
#else
        word |= __shfl_xor_sync(0xFFFFFFFFu, word, 1);
        word |= __shfl_xor_sync(0xFFFFFFFFu, word, 2);
        word |= __shfl_xor_sync(0xFFFFFFFFu, word, 4);
#endif
        if ((lane & 7u) == 0u) {
            const uint64_t word_idx = (block_start_kmer >> 5) + ((threadIdx.x >> 5) * 4u) + group;
            const uint64_t num_words = (num_kmers + 31ULL) >> 5;
            if (word_idx < num_words) {
                uint32_t* dst = bit_output + word_idx;
                asm volatile("st.global.cs.u32 [%0], %1;" : : "l"(dst), "r"(word) : "memory");
            }
        }
    }

    __device__ __forceinline__ void emit_spill(uint64_t kmer_index, bool present) const {
        if (present) {
            atomicOr(&bit_output[kmer_index >> 5], uint32_t{1} << (kmer_index & 31u));
        }
    }

    __device__ __forceinline__ void finalize_block() const {}
};

/// @brief Query output sink: fused block popcount accumulated into a single device counter.
struct CountQuerySink {
    uint64_t* total_hits_out;
    uint32_t local_hits{0};

    __device__ __forceinline__ void emit_primary(
        uint64_t /*block_start_kmer*/,
        uint32_t /*thread_offset*/,
        uint64_t /*block_kmers*/,
        uint32_t /*k_stride_val*/,
        uint32_t hit_mask,
        uint32_t /*open*/
    ) {
        local_hits += static_cast<uint32_t>(__popc(hit_mask));
    }

    __device__ __forceinline__ void emit_spill(uint64_t /*kmer_index*/, bool present) {
        if (present) {
            local_hits += 1u;
        }
    }

    __device__ __forceinline__ void finalize_block() {
        uint32_t warp_sum = local_hits;
#if __CUDA_ARCH__ >= 800
        warp_sum = __reduce_add_sync(0xFFFFFFFFu, warp_sum);
#else
        _Pragma("unroll")
        for (int offset = 16; offset > 0; offset >>= 1) {
            warp_sum += __shfl_down_sync(0xFFFFFFFFu, warp_sum, offset);
        }
#endif
        __shared__ uint32_t warp_totals[32];
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t warp = threadIdx.x >> 5;
        if (lane == 0u) {
            warp_totals[warp] = warp_sum;
        }
        __syncthreads();
        if (warp == 0u) {
            const uint32_t num_warps = blockDim.x >> 5;
            uint32_t block_sum = (lane < num_warps) ? warp_totals[lane] : 0u;
#if __CUDA_ARCH__ >= 800
            block_sum = __reduce_add_sync(0xFFFFFFFFu, block_sum);
#else
            _Pragma("unroll")
            for (int offset = 16; offset > 0; offset >>= 1) {
                block_sum += __shfl_down_sync(0xFFFFFFFFu, block_sum, offset);
            }
#endif
            if (lane == 0u && block_sum != 0u) {
                atomicAdd(
                    reinterpret_cast<unsigned long long*>(total_hits_out),
                    static_cast<unsigned long long>(block_sum)
                );
            }
        }
    }
};

/**
 * @brief Looks up the k-mers of a warp that were absent from a full primary shard.
 *
 * Such k-mers are few and scattered over lanes and stride offsets, so each spill level
 * packs the warp's open k-mers into @p queue, 32 at a time, and hands them out one per
 * lane.
 *
 * @param open  This lane's open k-mers, one bit per k-mer of its stride.
 * @param queue Shared memory for this warp, 32 entries.
 */
/**
 * @brief Spill chain queue slot @p idx (0..31) of the calling warp, inside the last 8
 * per-thread rank slots of that warp (never read by the previous warp).
 */
template <typename Config, uint32_t k_stride>
__device__ __forceinline__ uint32_t&
warp_chain_queue_slot(BlockAnchorRanks<Config, k_stride>& ranks, uint32_t idx) {
    const uint32_t warp = threadIdx.x / 32u;
    if constexpr (BlockAnchorRanks<Config, k_stride>::useGroupMin) {
        static_assert(
            BlockAnchorRanks<Config, k_stride>::numGroups <= 24, "The previous warp reads the queue"
        );
        return ranks.left.data[idx >> 3][warp * 32u + 24u + (idx & 7u)];
    } else {
        static_assert(
            BlockAnchorRanks<Config, k_stride>::threadRanks - k_stride <= 32 * k_stride - 32,
            "The previous warp reads the queue"
        );
        return (
            reinterpret_cast<uint32_t*>(ranks.left.vectors) + 32 * k_stride * (warp + 1u) - 32
        )[idx];
    }
}

template <typename Config, uint32_t k_stride, typename TileElem, typename QuerySink>
__device__ __forceinline__ void query_spill_chains(
    const TileElem* sequence_tile,
    uint64_t block_start_kmer,
    uint32_t thread_offset,
    uint32_t open,
    uint32_t packed_anchor_offsets,
    const filter_block<Config>* shards,
    uint64_t num_shards,
    QuerySink& sink,
    BlockAnchorRanks<Config, k_stride>& anchor_ranks
) {
    constexpr uint32_t full_warp = 0xFFFFFFFFu;
    // Queue entries hold a k-mer's block offset and, above it, its anchor offset.
    constexpr uint32_t index_bits = 16;
    static_assert(Config::cudaBlockSize * k_stride <= (1u << index_bits), "Block offsets overflow");
    static_assert(k_stride <= 4, "Packed anchor offsets fit 4 lanes per uint32_t");
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t lower_lanes = (1u << lane) - 1;
    // Ensure all lanes of this warp finished reading anchor_ranks before reusing its tail slots.
    __syncwarp();

    uint32_t entries[k_stride];
    _Pragma("unroll")
    for (uint32_t s = 0; s < k_stride; ++s) {
        const uint32_t ao = (packed_anchor_offsets >> (8u * s)) & 0xFFu;
        entries[s] = (thread_offset + s) | (ao << index_bits);
    }

#if __CUDA_ARCH__ == 900
    _Pragma("unroll 1")
#else
    _Pragma("unroll")
#endif
    for (uint32_t level = 1; level <= Config::spillLevels; ++level) {
        // Position of each open k-mer among the warp's, or past every chunk if closed.
        uint32_t slots[k_stride];
        uint32_t total = 0;
        _Pragma("unroll")
        for (uint32_t s = 0; s < k_stride; ++s) {
            const bool held = (open & (1u << s)) != 0;
            const uint32_t lanes = __ballot_sync(full_warp, held);
            slots[s] = held ? total + __popc(lanes & lower_lanes) : ~uint32_t{0};
            total += __popc(lanes);
        }
        if (total == 0) {
            return;
        }

        open = 0;
#if __CUDA_ARCH__ == 900
        _Pragma("unroll 1")
#else
        _Pragma("unroll")
#endif
        for (uint32_t r = 0; r < k_stride; ++r) {
            if (r * 32 >= total) {
                break;
            }
            _Pragma("unroll")
            for (uint32_t s = 0; s < k_stride; ++s) {
                if (slots[s] - r * 32 < 32) {
                    warp_chain_queue_slot<Config, k_stride>(anchor_ranks, slots[s] - r * 32) =
                        entries[s];
                }
            }
            __syncwarp();
            const uint32_t entry = warp_chain_queue_slot<Config, k_stride>(anchor_ranks, lane);
            __syncwarp();
            if (r * 32 + lane >= total) {
                continue;
            }
            const uint32_t local_idx = entry & ((1u << index_bits) - 1);
            packed_kmer_t<Config> kmer[1];
            pack_consecutive_kmers_from_tile<Config, 1>(sequence_tile, local_idx, kmer);
            const uint64_t shard = filter_ref<Config>::spill_shard_index(
                kmer[0], entry >> index_bits, level, num_shards
            );
            uint64_t w[Config::shardWords];
            load_shard_words4<Config>(shards, shard, w);
            if constexpr (Config::wideShards) {
                load_shard_words4<Config>(shards, shard, w + 4, 1);
            }
            const bool present = filter_ref<Config>::sectorized_contains_packed_kmer(kmer[0], w);
            if (!present && level < Config::spillLevels &&
                (w[3] & filter_block<Config>::fullFlag) != 0) {
                _Pragma("unroll")
                for (uint32_t j = 0; j < k_stride; ++j) {
                    if (j == r) {
                        entries[j] = entry;
                    }
                }
                open |= 1u << r;
            } else {
                sink.emit_spill(block_start_kmer + local_idx, present);
            }
        }
    }
}

/**
 * @brief Shared query path after a block symbol tile has been prepared.
 *
 * Used by both byte-sequence and dense-packed symbol kernels. Every thread of the block
 * must call this together.
 */
template <typename Config, uint32_t k_stride, typename TileElem, typename QuerySink>
__device__ __forceinline__ void contains_kmers_from_symbol_tile(
    const TileElem* sequence_tile,
    uint64_t block_start_kmer,
    uint64_t block_kmers,
    bool block_all_valid,
    const filter_block<Config>* shards,
    uint64_t num_shards,
    QuerySink& sink,
    BlockAnchorRanks<Config, k_stride>& anchor_ranks
) {
    // Lanes past the block's k-mers test nothing but still join the warp collectives.
    const uint32_t thread_offset = threadIdx.x * k_stride;
    const uint32_t kmer_valid_mask = build_stride_kmer_valid_mask<k_stride, Config>(
        thread_offset, block_kmers, block_all_valid, sequence_tile
    );

    packed_kmer_t<Config> kmers[k_stride];
    pack_consecutive_kmers_from_tile<Config, k_stride>(sequence_tile, thread_offset, kmers);
    const auto own_head =
        rank_block_anchors<Config, k_stride>(kmers[0], sequence_tile, anchor_ranks);
    uint32_t anchor_offsets_arr[k_stride];
    packed_kmer_t<Config> rc_first{};
    packed_kmer_t<Config> rc_last{};
    consecutive_kmer_anchor_offsets<Config, k_stride>(
        own_head, kmers, anchor_offsets_arr, anchor_ranks, &rc_first, &rc_last
    );
    uint32_t packed_anchor_offsets = 0;
    uint32_t mmer_offsets[k_stride];
    uint32_t mmer_pos[k_stride];
    _Pragma("unroll")
    for (uint32_t s = 0; s < k_stride; ++s) {
        packed_anchor_offsets |= (anchor_offsets_arr[s] & 0xFFu) << (8u * s);
        mmer_offsets[s] = sampled_window_offset<Config, Config::m>(anchor_offsets_arr[s]);
        mmer_pos[s] = thread_offset + s + mmer_offsets[s];
    }
    // K-mers absent from a full shard may sit further down its spill chain.
    uint32_t open = 0;
    uint32_t hit_mask = 0;
    constexpr uint32_t span = Config::findereSpan;
    constexpr bool use_grouped_query = (k_stride == 4) && (span >= k_stride) &&
                                       (SmerKeyWindow<Config, k_stride>::total_words <= 18);

    if constexpr (use_grouped_query) {
        // Precompute Group 0's (and, if needed, Group 1's) shard and issue L2 prefetches
        // before hashing s-mers so shard DRAM/L2 fetches overlap with s-mer hashing.
        const uint32_t p0 = mmer_pos[0];
        const uint32_t p3 = mmer_pos[k_stride - 1];
        const bool valid0 = (kmer_valid_mask & 1u) != 0u;
        uint32_t group0 = valid0 ? 1u : 0u;
        if (valid0) {
            _Pragma("unroll")
            for (uint32_t s = 1; s < k_stride; ++s) {
                if ((kmer_valid_mask & (1u << s)) != 0u && mmer_pos[s] == p0) {
                    group0 |= 1u << s;
                }
            }
        }
        uint32_t remaining = kmer_valid_mask & ~group0;
        const bool has_g1 = (remaining & (1u << (k_stride - 1))) != 0u;
        uint32_t group1 = 0u;
        if (has_g1) {
            group1 = 1u << (k_stride - 1);
            _Pragma("unroll")
            for (uint32_t s = 1; s < k_stride - 1; ++s) {
                if ((remaining & (1u << s)) != 0u && mmer_pos[s] == p3) {
                    group1 |= 1u << s;
                }
            }
        }
        const uint64_t mmer0 = extract_canonical_subwindow_from_rc<Config, Config::m>(
            kmers[0], rc_first, mmer_offsets[0]
        );
        const uint64_t shard0 = filter_ref<Config>::canonical_mmer_shard_index(mmer0, num_shards);
        const uint64_t mmer3 =
            has_g1 ? extract_canonical_subwindow_from_rc<Config, Config::m>(
                         kmers[k_stride - 1], rc_last, mmer_offsets[k_stride - 1]
                     )
                   : uint64_t{0};
        const uint64_t shard3 =
            has_g1 ? filter_ref<Config>::canonical_mmer_shard_index(mmer3, num_shards)
                   : uint64_t{0};
        if (has_g1) {
            prefetchGlobalL2(shards + shard3);
        }
        SmerKeyWindow<Config, k_stride> smer_keys;
        consecutive_kmer_smer_keys<Config, k_stride>(kmers, smer_keys, &rc_first, &rc_last);

        // shortcut: wide shards mux their words in registers on every GPU, give the
        // scratchpad 16 rows if their positive queries matter on Hopper.
#if __CUDA_ARCH__ == 900
        // On Hopper (sm_90: 256 KB unified L1/smem, half-rate INT32 ALU), offload 4/8-to-1
        // word muxing on positive queries onto the idle MIO/LDS pipe via a bank-conflict-free
        // transposed scratchpad without adding an extra block barrier.
        constexpr bool use_smem_word_mux = !Config::wideShards && (Config::hashCount <= 3);
#elif __CUDA_ARCH__ >= 1000
        // On Blackwell (sm_100+), H=3 positive queries saturate ALU Heavy (>82%) while LSU is
        // ~15% utilized; lazy smem word mux offloads H=3 word selection onto idle LDS.
        constexpr bool use_smem_word_mux = !Config::wideShards && (Config::hashCount == 3);
#else
        constexpr bool use_smem_word_mux = false;
#endif
        __shared__ uint32_t warp_shards[use_smem_word_mux ? (Config::cudaBlockSize / 32u) : 1u]
                                       [use_smem_word_mux ? 8u : 1u][use_smem_word_mux ? 32u : 1u];
        const uint32_t warp = threadIdx.x >> 5;
        const uint32_t lane = threadIdx.x & 31u;

        auto test_shard_one = [&](uint64_t shard, uint32_t group, bool& is_full) -> uint32_t {
            uint64_t w[Config::shardWords];
            // A wide shard loads the block of the s-mer all k-mers of the stride share
            // first: most absent k-mers miss there and never touch the other block.
            uint32_t first_block = 0;
            if constexpr (Config::wideShards) {
                first_block = filter_block<Config>::smerBlock(smer_keys[k_stride - 1]);
            }
            load_shard_words4<Config>(shards, shard, w, first_block);
            is_full = (w[3] & filter_block<Config>::fullFlag) != 0;
            auto smer_hit = [&](typename filter_block<Config>::smer_key key) -> bool {
                if constexpr (use_smem_word_mux) {
                    if constexpr (Config::hashCount == 1) {
                        const uint32_t addr =
                            filter_block<Config>::template sectorizedBitAddress<0>(key);
                        const uint32_t word = warp_shards[warp][addr >> 5][lane];
                        return ((word >> (addr & 31u)) & 1u) != 0u;
                    } else if constexpr (Config::hashCount == 2) {
                        const uint32_t a0 =
                            filter_block<Config>::template sectorizedBitAddress<0>(key);
                        const uint32_t a1 =
                            filter_block<Config>::template sectorizedBitAddress<1>(key);
                        const uint32_t w0 = warp_shards[warp][a0 >> 5][lane];
                        const uint32_t w1 = warp_shards[warp][4u + (a1 >> 5)][lane];
                        uint32_t hits = (w0 >> (a0 & 31u)) & (w1 >> (a1 & 31u));
                        asm("" : "+r"(hits));
                        return (hits & 1u) != 0u;
                    } else {
                        static_assert(Config::hashCount == 3);
                        const uint32_t a0 =
                            filter_block<Config>::template sectorizedBitAddress<0>(key);
                        const uint32_t a1 =
                            filter_block<Config>::template sectorizedBitAddress<1>(key);
                        const uint32_t a2 =
                            filter_block<Config>::template sectorizedBitAddress<2>(key);
                        const uint32_t w0 = warp_shards[warp][a0 >> 5][lane];
                        const uint32_t w1 = warp_shards[warp][4u + (a1 >> 5)][lane];
                        const uint32_t w2 = warp_shards[warp][a2 >> 5][lane];
                        uint32_t hits =
                            (w0 >> (a0 & 31u)) & (w1 >> (a1 & 31u)) & (w2 >> (a2 & 31u));
                        asm("" : "+r"(hits));
                        return (hits & 1u) != 0u;
                    }
                } else {
                    if constexpr (Config::wideShards) {
                        return filter_ref<Config>::smer_bits_set_shard(key, w, first_block);
                    } else {
                        return filter_ref<Config>::smer_bits_set(key, w);
                    }
                }
            };
            uint32_t alive = group;
            constexpr bool lazy_smem_mux = use_smem_word_mux && (Config::hashCount >= 2);
            if constexpr (Config::wideShards) {
                // The other block's words are set on every path: a register set on some
                // paths only stays live from kernel entry.
                _Pragma("unroll")
                for (uint32_t i = 0; i < 4; ++i) {
                    w[4 + i] = w[i];
                }
                if (!filter_ref<Config>::smer_bits_set(smer_keys[k_stride - 1], w)) {
                    alive = 0u;
                } else {
                    load_shard_words4<Config>(shards, shard, w + 4, first_block ^ 1u);
                }
            } else if constexpr (lazy_smem_mux) {
                // For H >= 2, most negative queries miss on the first common s-mer (~93% at
                // 26% fill), so testing it in registers skips all 8 shared-memory word stores.
                if (!filter_ref<Config>::smer_bits_set(smer_keys[k_stride - 1], w)) {
                    alive = 0u;
                } else {
                    warp_shards[warp][0][lane] = static_cast<uint32_t>(w[0]);
                    warp_shards[warp][1][lane] = static_cast<uint32_t>(w[0] >> 32);
                    warp_shards[warp][2][lane] = static_cast<uint32_t>(w[1]);
                    warp_shards[warp][3][lane] = static_cast<uint32_t>(w[1] >> 32);
                    warp_shards[warp][4][lane] = static_cast<uint32_t>(w[2]);
                    warp_shards[warp][5][lane] = static_cast<uint32_t>(w[2] >> 32);
                    warp_shards[warp][6][lane] = static_cast<uint32_t>(w[3]);
                    warp_shards[warp][7][lane] = static_cast<uint32_t>(w[3] >> 32);
                }
            } else if constexpr (use_smem_word_mux) {
                warp_shards[warp][0][lane] = static_cast<uint32_t>(w[0]);
                warp_shards[warp][1][lane] = static_cast<uint32_t>(w[0] >> 32);
                warp_shards[warp][2][lane] = static_cast<uint32_t>(w[1]);
                warp_shards[warp][3][lane] = static_cast<uint32_t>(w[1] >> 32);
                warp_shards[warp][4][lane] = static_cast<uint32_t>(w[2]);
                warp_shards[warp][5][lane] = static_cast<uint32_t>(w[2] >> 32);
                warp_shards[warp][6][lane] = static_cast<uint32_t>(w[3]);
                warp_shards[warp][7][lane] = static_cast<uint32_t>(w[3] >> 32);
            }
            constexpr uint32_t first_loop_p =
                (lazy_smem_mux || Config::wideShards) ? k_stride : (k_stride - 1u);
            _Pragma("unroll")
            for (uint32_t p = first_loop_p; p < span; ++p) {
                if (alive == 0u) {
                    break;
                }
                if (!smer_hit(smer_keys[p])) {
                    alive = 0u;
                }
            }
            if (alive != 0u) {
                _Pragma("unroll")
                for (uint32_t p = k_stride - 1; p-- > 0;) {
                    const uint32_t m = (uint32_t{1} << (p + 1u)) - 1u;
                    if ((alive & m) != 0u && !smer_hit(smer_keys[p])) {
                        alive &= ~m;
                    }
                }
                _Pragma("unroll")
                for (uint32_t p = span; p < span + k_stride - 1; ++p) {
                    const uint32_t first_s = p - span + 1u;
                    const uint32_t m =
                        ((uint32_t{1} << k_stride) - 1u) & ~((uint32_t{1} << first_s) - 1u);
                    if ((alive & m) != 0u && !smer_hit(smer_keys[p])) {
                        alive &= ~m;
                    }
                }
            }
            return alive;
        };

        auto test_shard = [&](uint64_t shard, uint64_t mmer_for_alt, uint32_t group) {
            bool is_full_a = false;
            const uint32_t alive_a = test_shard_one(shard, group, is_full_a);
            hit_mask |= alive_a;
            const uint32_t missed = group & ~alive_a;
            if constexpr (Config::twoChoice) {
                if (missed != 0u) {
                    const uint64_t alt_shard =
                        filter_ref<Config>::canonical_mmer_alt_shard_index(mmer_for_alt, num_shards);
                    bool is_full_b = false;
                    const uint32_t alive_b = test_shard_one(alt_shard, missed, is_full_b);
                    hit_mask |= alive_b;
                    if (is_full_a && is_full_b) {
                        open |= missed & ~alive_b;
                    }
                }
            } else {
                (void)mmer_for_alt;
                if (is_full_a) {
                    open |= missed;
                }
            }
        };

        // Group 0: all valid k-mers sharing p0 (~72% of lanes finish here with 1 hash).
        if (valid0) {
            test_shard(shard0, mmer0, group0);
        }
        // Group 1: remaining k-mers sharing p3 (~99% of boundary lanes finish here).
        if (__any_sync(0xFFFFFFFFu, remaining != 0u)) {
            if (has_g1) {
                test_shard(shard3, mmer3, group1);
            }
            remaining &= ~group1;

            // Rare (<1%): middle k-mers (s=1 or s=2) with a third distinct minimizer.
            if (__any_sync(0xFFFFFFFFu, remaining != 0u)) {
                _Pragma("unroll")
                for (uint32_t s = 1; s < k_stride - 1; ++s) {
                    if ((remaining & (1u << s)) != 0u) {
                        const uint32_t ao = (packed_anchor_offsets >> (8u * s)) & 0xFFu;
                        const uint32_t pos =
                            thread_offset + s + sampled_window_offset<Config, Config::m>(ao);
                        const uint64_t mmer =
                            pack_kmer_from_tile<Config, Config::m>(sequence_tile, pos);
                        const uint64_t shard =
                            filter_ref<Config>::packed_mmer_shard_index(mmer, num_shards);
                        uint64_t w[Config::shardWords];
                        load_shard_words4<Config>(shards, shard, w);
                        if constexpr (Config::wideShards) {
                            load_shard_words4<Config>(shards, shard, w + 4, 1);
                        }
                        const bool present =
                            filter_ref<Config>::sectorized_contains_smer_keys(smer_keys, s, w);
                        if (present) {
                            hit_mask |= 1u << s;
                        } else if constexpr (Config::twoChoice) {
                            const bool full_a = (w[3] & filter_block<Config>::fullFlag) != 0;
                            const uint64_t alt_shard =
                                filter_ref<Config>::packed_mmer_alt_shard_index(mmer, num_shards);
                            uint64_t wb[Config::shardWords];
                            load_shard_words4<Config>(shards, alt_shard, wb);
                            if constexpr (Config::wideShards) {
                                load_shard_words4<Config>(shards, alt_shard, wb + 4, 1);
                            }
                            if (filter_ref<Config>::sectorized_contains_smer_keys(
                                    smer_keys, s, wb
                                )) {
                                hit_mask |= 1u << s;
                            } else if (full_a && (wb[3] & filter_block<Config>::fullFlag) != 0) {
                                open |= 1u << s;
                            }
                        } else if ((w[3] & filter_block<Config>::fullFlag) != 0) {
                            open |= 1u << s;
                        }
                    }
                }
            }
        }
    } else {
        SmerKeyWindow<Config, k_stride> smer_keys;
        consecutive_kmer_smer_keys<Config, k_stride>(kmers, smer_keys, &rc_first, &rc_last);
        _Pragma("unroll")
        for (uint32_t s = 0; s < k_stride; ++s) {
            const uint64_t local_idx = thread_offset + s;
            if (local_idx >= block_kmers) {
                break;
            }
            if (!(kmer_valid_mask & (1u << s))) {
                continue;
            }

            const uint64_t mmer =
                extractPackedSubwindow<Config, Config::m, Config::k>(kmers[s], mmer_offsets[s]);
            const uint64_t shard = filter_ref<Config>::packed_mmer_shard_index(mmer, num_shards);
            uint64_t w[Config::shardWords];
            load_shard_words4<Config>(shards, shard, w);
            if constexpr (Config::wideShards) {
                load_shard_words4<Config>(shards, shard, w + 4, 1);
            }
            const bool present = filter_ref<Config>::sectorized_contains_smer_keys(smer_keys, s, w);
            if (present) {
                hit_mask |= 1u << s;
            } else if constexpr (Config::twoChoice) {
                const bool full_a = (w[3] & filter_block<Config>::fullFlag) != 0;
                const uint64_t alt_shard =
                    filter_ref<Config>::packed_mmer_alt_shard_index(mmer, num_shards);
                uint64_t wb[Config::shardWords];
                load_shard_words4<Config>(shards, alt_shard, wb);
                if constexpr (Config::wideShards) {
                    load_shard_words4<Config>(shards, alt_shard, wb + 4, 1);
                }
                if (filter_ref<Config>::sectorized_contains_smer_keys(smer_keys, s, wb)) {
                    hit_mask |= 1u << s;
                } else if (full_a && (wb[3] & filter_block<Config>::fullFlag) != 0) {
                    open |= 1u << s;
                }
            } else if ((w[3] & filter_block<Config>::fullFlag) != 0) {
                open |= 1u << s;
            }
        }
    }

    sink.emit_primary(block_start_kmer, thread_offset, block_kmers, k_stride, hit_mask, open);

    if constexpr (Config::spillLevels > 0) {
        if (__any_sync(0xFFFFFFFFu, open != 0)) {
            query_spill_chains<Config, k_stride>(
                sequence_tile,
                block_start_kmer,
                thread_offset,
                open,
                packed_anchor_offsets,
                shards,
                num_shards,
                sink,
                anchor_ranks
            );
        }
    }
    sink.finalize_block();
}

/// @brief Insert shard index bit that marks the last spill level, which takes any run.
inline constexpr uint64_t kUncappedShard = uint64_t{1} << 63;
/// @brief Insert target of a k-mer that is not inserted in this pass.
inline constexpr uint64_t kNoShard = ~uint64_t{0};

/**
 * @brief Shard that takes an inserted k-mer, starting from its precomputed primary shard.
 *
 * This is the k-mer's minimizer shard until that shard is full: flagged, or holding
 * @ref Config::shardCapBits set bits. A full shard keeps the k-mers it already contains
 * and passes the others down their spill chain. The last shard of the chain takes them
 * either way and comes back tagged @ref kUncappedShard.
 *
 * The packed k-mer is reconstructed from @p sequence_tile only when the primary shard is
 * full and does not already hold the k-mer, keeping @c kmers[k_stride] out of live
 * registers across the probe loop.
 */
template <typename Config, typename TileElem, typename Keys>
__device__ __forceinline__ uint64_t insert_shard_index(
    filter_block<Config>* shards,
    uint64_t num_shards,
    uint64_t primary_shard,
    const TileElem* sequence_tile,
    uint64_t kmer_tile_offset,
    uint32_t anchor_offset,
    const Keys& smer_keys,
    uint32_t smer_offset,
    bool& primary_open,
    int shard_cap_bits = static_cast<int>(Config::shardCapBits)
) {
    uint64_t shard = primary_shard;
    primary_open = Config::spillLevels == 0;
    packed_kmer_t<Config> kmer{};
    bool have_kmer = false;
    _Pragma("unroll")
    for (uint32_t level = 1; level <= Config::spillLevels; ++level) {
        uint64_t* words = shards[shard].words;
        uint64_t w[4];
        load_shard_words4_coherent(words, w);
        if ((w[3] & filter_block<Config>::fullFlag) == 0) {
            const int bits = cuda::std::popcount(w[0]) + cuda::std::popcount(w[1]) +
                             cuda::std::popcount(w[2]) + cuda::std::popcount(w[3]);
            // Level-1 spill shards allow +24 bits over a tight primary cap before cascading to
            // level 2.
            const int level_cap = (level == 1u) ? shard_cap_bits : min(shard_cap_bits + 24, 160);
            if (bits < level_cap) {
                primary_open = level == 1;
                return shard;
            }
            atomicOrWord(&words[3], filter_block<Config>::fullFlag);
        }
        if (filter_ref<Config>::sectorized_contains_smer_keys(smer_keys, smer_offset, w)) {
            return shard;
        }
        if (!have_kmer) {
            kmer = pack_kmer_from_tile<Config, Config::k>(sequence_tile, kmer_tile_offset);
            have_kmer = true;
        }
        shard = filter_ref<Config>::spill_shard_index(kmer, anchor_offset, level, num_shards);
    }
    return shard | kUncappedShard;
}

/// @brief @ref insert_shard_index for wide shards (@ref Config::wideShards): the same steps
/// over the words of every filter block of the shard.
template <typename Config, typename TileElem, typename Keys>
    requires Config::wideShards
__device__ __forceinline__ uint64_t insert_shard_index(
    filter_block<Config>* shards,
    uint64_t num_shards,
    uint64_t primary_shard,
    const TileElem* sequence_tile,
    uint64_t kmer_tile_offset,
    uint32_t anchor_offset,
    const Keys& smer_keys,
    uint32_t smer_offset,
    bool& primary_open,
    int shard_cap_bits = static_cast<int>(Config::shardCapBits)
) {
    uint64_t shard = primary_shard;
    primary_open = Config::spillLevels == 0;
    packed_kmer_t<Config> kmer{};
    bool have_kmer = false;
    _Pragma("unroll")
    for (uint32_t level = 1; level <= Config::spillLevels; ++level) {
        uint64_t* words = shards[shard].words;
        uint64_t w[Config::shardWords];
        load_shard_words_coherent<Config>(words, w);
        if (!shard_words_full<Config>(w)) {
            const int bits = shard_words_popcount<Config>(w);
            // Level-1 spill shards allow +24 bits over a tight primary cap before cascading to
            // level 2.
            constexpr int blocks = static_cast<int>(Config::shardBlocks);
            const int level_cap =
                (level == 1u) ? shard_cap_bits : min(shard_cap_bits + 24 * blocks, 160 * blocks);
            if (bits < level_cap) {
                primary_open = level == 1;
                return shard;
            }
            flag_shard_full<Config>(words);
        }
        if (filter_ref<Config>::sectorized_contains_smer_keys(smer_keys, smer_offset, w)) {
            return shard;
        }
        if (!have_kmer) {
            kmer = pack_kmer_from_tile<Config, Config::k>(sequence_tile, kmer_tile_offset);
            have_kmer = true;
        }
        shard = filter_ref<Config>::spill_shard_index(kmer, anchor_offset, level, num_shards);
    }
    return shard | kUncappedShard;
}

/**
 * @brief Pass 1+ shard selector for two-choice mode when both primary choices were refused
 * or a warp exceeded @ref RunQueue capacity.
 */
template <typename Config, typename TileElem, typename Keys>
__device__ __forceinline__ uint64_t insert_shard_index_two_choice(
    filter_block<Config>* shards,
    uint64_t num_shards,
    uint64_t primary_a,
    uint64_t primary_b,
    const TileElem* sequence_tile,
    uint64_t kmer_tile_offset,
    uint32_t anchor_offset,
    const Keys& smer_keys,
    uint32_t smer_offset,
    int shard_cap_bits = static_cast<int>(Config::shardCapBits)
) {
    constexpr uint64_t flag = filter_block<Config>::fullFlag;
    uint64_t wa[4];
    uint64_t wb[4];
    load_shard_words4_coherent(shards[primary_a].words, wa);
    load_shard_words4_coherent(shards[primary_b].words, wb);
    if (filter_ref<Config>::sectorized_contains_smer_keys(smer_keys, smer_offset, wa)) {
        return primary_a;
    }
    if (filter_ref<Config>::sectorized_contains_smer_keys(smer_keys, smer_offset, wb)) {
        return primary_b;
    }
    const int pop_a = cuda::std::popcount(wa[0]) + cuda::std::popcount(wa[1]) +
                      cuda::std::popcount(wa[2]) + cuda::std::popcount(wa[3] & ~flag);
    const int pop_b = cuda::std::popcount(wb[0]) + cuda::std::popcount(wb[1]) +
                      cuda::std::popcount(wb[2]) + cuda::std::popcount(wb[3] & ~flag);
    if constexpr (Config::spillLevels == 0) {
        return ((pop_a <= pop_b) ? primary_a : primary_b) | kUncappedShard;
    }
    const bool full_a = (wa[3] & flag) != 0;
    const bool full_b = (wb[3] & flag) != 0;
    const bool ok_a = !full_a && (pop_a < shard_cap_bits);
    const bool ok_b = !full_b && (pop_b < shard_cap_bits);
    if (ok_a || ok_b) {
        if (ok_a && ok_b) {
            return (pop_a <= pop_b) ? primary_a : primary_b;
        }
        return ok_a ? primary_a : primary_b;
    }
    if (!full_a) {
        atomicOrWord(&shards[primary_a].words[3], flag);
    }
    if (!full_b) {
        atomicOrWord(&shards[primary_b].words[3], flag);
    }
    const auto kmer = pack_kmer_from_tile<Config, Config::k>(sequence_tile, kmer_tile_offset);
    uint64_t shard = filter_ref<Config>::spill_shard_index(kmer, anchor_offset, 1u, num_shards);
    if constexpr (Config::spillLevels == 2) {
        uint64_t* words = shards[shard].words;
        uint64_t w[4];
        load_shard_words4_coherent(words, w);
        if ((w[3] & flag) == 0) {
            const int bits = cuda::std::popcount(w[0]) + cuda::std::popcount(w[1]) +
                             cuda::std::popcount(w[2]) + cuda::std::popcount(w[3]);
            const int level_cap = min(shard_cap_bits + 24, 160);
            if (bits < level_cap) {
                return shard;
            }
            atomicOrWord(&words[3], flag);
        }
        if (filter_ref<Config>::sectorized_contains_smer_keys(smer_keys, smer_offset, w)) {
            return shard;
        }
        shard = filter_ref<Config>::spill_shard_index(kmer, anchor_offset, 2u, num_shards);
    }
    return shard | kUncappedShard;
}

/// @brief @ref insert_shard_index_two_choice for wide shards (@ref Config::wideShards): the
/// same steps over the words of every filter block of the shard.
template <typename Config, typename TileElem, typename Keys>
    requires Config::wideShards
__device__ __forceinline__ uint64_t insert_shard_index_two_choice(
    filter_block<Config>* shards,
    uint64_t num_shards,
    uint64_t primary_a,
    uint64_t primary_b,
    const TileElem* sequence_tile,
    uint64_t kmer_tile_offset,
    uint32_t anchor_offset,
    const Keys& smer_keys,
    uint32_t smer_offset,
    int shard_cap_bits = static_cast<int>(Config::shardCapBits)
) {
    uint64_t wa[Config::shardWords];
    uint64_t wb[Config::shardWords];
    load_shard_words_coherent<Config>(shards[primary_a].words, wa);
    load_shard_words_coherent<Config>(shards[primary_b].words, wb);
    if (filter_ref<Config>::sectorized_contains_smer_keys(smer_keys, smer_offset, wa)) {
        return primary_a;
    }
    if (filter_ref<Config>::sectorized_contains_smer_keys(smer_keys, smer_offset, wb)) {
        return primary_b;
    }
    const int pop_a = shard_words_popcount<Config>(wa);
    const int pop_b = shard_words_popcount<Config>(wb);
    if constexpr (Config::spillLevels == 0) {
        return ((pop_a <= pop_b) ? primary_a : primary_b) | kUncappedShard;
    }
    const bool full_a = shard_words_full<Config>(wa);
    const bool full_b = shard_words_full<Config>(wb);
    const bool ok_a = !full_a && (pop_a < shard_cap_bits);
    const bool ok_b = !full_b && (pop_b < shard_cap_bits);
    if (ok_a || ok_b) {
        if (ok_a && ok_b) {
            return (pop_a <= pop_b) ? primary_a : primary_b;
        }
        return ok_a ? primary_a : primary_b;
    }
    if (!full_a) {
        flag_shard_full<Config>(shards[primary_a].words);
    }
    if (!full_b) {
        flag_shard_full<Config>(shards[primary_b].words);
    }
    const auto kmer = pack_kmer_from_tile<Config, Config::k>(sequence_tile, kmer_tile_offset);
    uint64_t shard = filter_ref<Config>::spill_shard_index(kmer, anchor_offset, 1u, num_shards);
    if constexpr (Config::spillLevels == 2) {
        uint64_t* words = shards[shard].words;
        uint64_t w[Config::shardWords];
        load_shard_words_coherent<Config>(words, w);
        if (!shard_words_full<Config>(w)) {
            const int bits = shard_words_popcount<Config>(w);
            constexpr int blocks = static_cast<int>(Config::shardBlocks);
            const int level_cap = min(shard_cap_bits + 24 * blocks, 160 * blocks);
            if (bits < level_cap) {
                return shard;
            }
            flag_shard_full<Config>(words);
        }
        if (filter_ref<Config>::sectorized_contains_smer_keys(smer_keys, smer_offset, w)) {
            return shard;
        }
        shard = filter_ref<Config>::spill_shard_index(kmer, anchor_offset, 2u, num_shards);
    }
    return shard | kUncappedShard;
}

/**
 * @brief Compare-and-swaps @p Count adjacent words from @p expected to
 * @p expected | @p masks, two at once as one 128-bit operation, and stores the words
 * found in @p seen.
 */
template <uint32_t Count>
__device__ __forceinline__ void
cas_words(uint64_t* words, const uint64_t* expected, const uint64_t* masks, uint64_t* seen) {
    if constexpr (Count == 2) {
        struct alignas(16) WordPair {
            uint64_t lo;
            uint64_t hi;
        };
        const WordPair found = atomicCAS(
            reinterpret_cast<WordPair*>(words),
            WordPair{expected[0], expected[1]},
            WordPair{expected[0] | masks[0], expected[1] | masks[1]}
        );
        seen[0] = found.lo;
        seen[1] = found.hi;
    } else {
        static_assert(Count == 1);
        seen[0] = atomicCAS(
            reinterpret_cast<unsigned long long*>(words),
            static_cast<unsigned long long>(expected[0]),
            static_cast<unsigned long long>(expected[0] | masks[0])
        );
    }
}

/**
 * @brief ORs the word masks of one run of same-shard k-mers into its shard.
 *
 * Concurrent runs can all find a shard below @ref Config::shardCapBits, so no word of a
 * capped shard gets more than a quarter of @ref Config::shardCeilingBits set bits: each
 * word is updated by compare-and-swap, and a run that would cross the ceiling flags the
 * shard full and is refused. Words that already hold the run's bits, as for the k-mers
 * of a repeat, are left alone.
 *
 * @param shard Index from @ref insert_shard_index; not read when @p masks are all zero.
 * @return @c false when the run was refused.
 */
template <typename Config>
__device__ __forceinline__ bool apply_run_loaded(
    uint64_t* words,
    uint64_t (&w)[4],
    const uint64_t* masks,
    int shard_ceiling
) {
    constexpr uint64_t flag = filter_block<Config>::fullFlag;
#if __CUDA_ARCH__ >= 900
    constexpr uint32_t cas_width = 2;
#else
    constexpr uint32_t cas_width = 1;
#endif
    uint32_t pending = 0;
    _Pragma("unroll")
    for (uint32_t i = 0; i < 4; ++i) {
        pending |= ((masks[i] & ~w[i]) != 0 ? 1u : 0u) << i;
    }
    const int word_ceiling = min((shard_ceiling + 16) / 4, 62);
    while (pending != 0) {
        const int b0 = cuda::std::popcount(w[0] | masks[0]);
        const int b1 = cuda::std::popcount(w[1] | masks[1]);
        const int b2 = cuda::std::popcount(w[2] | masks[2]);
        const int b3 = cuda::std::popcount((w[3] | masks[3]) & ~flag);
        const int max_word = max(max(b0, b1), max(b2, b3));
        if (b0 + b1 + b2 + b3 > shard_ceiling || max_word > word_ceiling) {
            atomicOrWord(&words[3], flag);
            return false;
        }
        // All compare-and-swaps go out before any result is read: one round trip per try.
        // A word not sent reads back unchanged. A result set on some paths only would keep
        // its register live from kernel entry.
        uint64_t seen[4];
        _Pragma("unroll")
        for (uint32_t i = 0; i < 4; i += cas_width) {
            _Pragma("unroll")
            for (uint32_t j = 0; j < cas_width; ++j) {
                seen[i + j] = w[i + j];
            }
            if (((pending >> i) & ((1u << cas_width) - 1)) != 0) {
                cas_words<cas_width>(&words[i], &w[i], &masks[i], &seen[i]);
            }
        }
        // A failed swap wrote none of its words, so all of them go again.
        uint32_t retry = 0;
        _Pragma("unroll")
        for (uint32_t i = 0; i < 4; i += cas_width) {
            bool failed = false;
            _Pragma("unroll")
            for (uint32_t j = 0; j < cas_width; ++j) {
                failed |= seen[i + j] != w[i + j];
            }
            if (failed) {
                _Pragma("unroll")
                for (uint32_t j = 0; j < cas_width; ++j) {
                    w[i + j] = seen[i + j];
                    retry |= ((masks[i + j] & ~w[i + j]) != 0 ? 1u : 0u) << (i + j);
                }
            }
        }
        pending = retry;
    }
    return true;
}

/// @brief @ref apply_run_loaded for wide shards (@ref Config::wideShards): the same steps
/// over the words of every filter block of the shard.
template <typename Config>
    requires Config::wideShards
__device__ __forceinline__ bool apply_run_loaded(
    uint64_t* words,
    uint64_t (&w)[Config::shardWords],
    const uint64_t* masks,
    int shard_ceiling
) {
    constexpr uint64_t flag = filter_block<Config>::fullFlag;
#if __CUDA_ARCH__ >= 900
    constexpr uint32_t cas_width = 2;
#else
    constexpr uint32_t cas_width = 1;
#endif
    constexpr uint32_t num_words = Config::shardWords;
    uint32_t pending = 0;
    _Pragma("unroll")
    for (uint32_t i = 0; i < num_words; ++i) {
        pending |= ((masks[i] & ~w[i]) != 0 ? 1u : 0u) << i;
    }
    const int word_ceiling =
        min((shard_ceiling + 4 * static_cast<int>(num_words)) / static_cast<int>(num_words), 62);
    while (pending != 0) {
        int set_bits = 0;
        int max_word = 0;
        _Pragma("unroll")
        for (uint32_t i = 0; i < num_words; ++i) {
            const bool flag_word = i % Config::blockWordCount == Config::blockWordCount - 1;
            const int bits =
                cuda::std::popcount((w[i] | masks[i]) & ~(flag_word ? flag : uint64_t{0}));
            set_bits += bits;
            max_word = max(max_word, bits);
        }
        if (set_bits > shard_ceiling || max_word > word_ceiling) {
            flag_shard_full<Config>(words);
            return false;
        }
        // All compare-and-swaps go out before any result is read: one round trip per try.
        // A word not sent reads back unchanged. A result set on some paths only would keep
        // its register live from kernel entry.
        uint64_t seen[num_words];
        _Pragma("unroll")
        for (uint32_t i = 0; i < num_words; i += cas_width) {
            _Pragma("unroll")
            for (uint32_t j = 0; j < cas_width; ++j) {
                seen[i + j] = w[i + j];
            }
            if (((pending >> i) & ((1u << cas_width) - 1)) != 0) {
                cas_words<cas_width>(&words[i], &w[i], &masks[i], &seen[i]);
            }
        }
        // A failed swap wrote none of its words, so all of them go again.
        uint32_t retry = 0;
        _Pragma("unroll")
        for (uint32_t i = 0; i < num_words; i += cas_width) {
            bool failed = false;
            _Pragma("unroll")
            for (uint32_t j = 0; j < cas_width; ++j) {
                failed |= seen[i + j] != w[i + j];
            }
            if (failed) {
                _Pragma("unroll")
                for (uint32_t j = 0; j < cas_width; ++j) {
                    w[i + j] = seen[i + j];
                    retry |= ((masks[i + j] & ~w[i + j]) != 0 ? 1u : 0u) << (i + j);
                }
            }
        }
        pending = retry;
    }
    return true;
}

template <typename Config>
__device__ __forceinline__ bool apply_run(
    filter_block<Config>* shards,
    uint64_t shard,
    const uint64_t* masks,
    int shard_ceiling = static_cast<int>(Config::shardCapBits + 16u)
) {
    if ((masks[0] | masks[1] | masks[2] | masks[3]) == 0) {
        return true;
    }
    uint64_t* words = shards[shard & ~kUncappedShard].words;
    uint64_t w[4];
    load_shard_words4_coherent(words, w);
    if ((shard & kUncappedShard) != 0) {
        _Pragma("unroll")
        for (uint32_t i = 0; i < 4; ++i) {
            if ((masks[i] & ~w[i]) != 0) {
                atomicOrWord(&words[i], masks[i]);
            }
        }
        return true;
    }
    return apply_run_loaded<Config>(words, w, masks, shard_ceiling);
}

/// @brief @ref apply_run for wide shards (@ref Config::wideShards): the same steps
/// over the words of every filter block of the shard.
template <typename Config>
    requires Config::wideShards
__device__ __forceinline__ bool apply_run(
    filter_block<Config>* shards,
    uint64_t shard,
    const uint64_t* masks,
    int shard_ceiling = static_cast<int>(Config::shardCapBits + 16u * Config::shardBlocks)
) {
    uint64_t any_mask = 0;
    _Pragma("unroll")
    for (uint32_t i = 0; i < Config::shardWords; ++i) {
        any_mask |= masks[i];
    }
    if (any_mask == 0) {
        return true;
    }
    uint64_t* words = shards[shard & ~kUncappedShard].words;
    uint64_t w[Config::shardWords];
    load_shard_words_coherent<Config>(words, w);
    if ((shard & kUncappedShard) != 0) {
        _Pragma("unroll")
        for (uint32_t i = 0; i < Config::shardWords; ++i) {
            if ((masks[i] & ~w[i]) != 0) {
                atomicOrWord(&words[i], masks[i]);
            }
        }
        return true;
    }
    return apply_run_loaded<Config>(words, w, masks, shard_ceiling);
}

/**
 * @brief BlowChoc cost-aware two-choice primary run placement.
 *
 * Loads both candidate primary shards once for the entire warp run, skips writes when
 * either already contains the run's bits, otherwise picks the choice minimising
 * @c popcount(w) + 2 * new_bits and falls back to the second choice on a CAS refusal.
 */
template <typename Config>
__device__ __forceinline__ bool apply_run_two_choice(
    filter_block<Config>* shards,
    uint64_t shard_a,
    uint64_t shard_b,
    const uint64_t* masks,
    int shard_cap_bits,
    int shard_ceiling
) {
    if ((masks[0] | masks[1] | masks[2] | masks[3]) == 0) {
        return true;
    }
    constexpr uint64_t flag = filter_block<Config>::fullFlag;
    uint64_t* words_a = shards[shard_a].words;
    uint64_t* words_b = shards[shard_b].words;
    uint64_t wa[4];
    uint64_t wb[4];
    load_shard_words4_coherent(words_a, wa);
    load_shard_words4_coherent(words_b, wb);

    const int new_a = cuda::std::popcount(masks[0] & ~wa[0]) +
                      cuda::std::popcount(masks[1] & ~wa[1]) +
                      cuda::std::popcount(masks[2] & ~wa[2]) +
                      cuda::std::popcount(masks[3] & ~wa[3]);
    const int new_b = cuda::std::popcount(masks[0] & ~wb[0]) +
                      cuda::std::popcount(masks[1] & ~wb[1]) +
                      cuda::std::popcount(masks[2] & ~wb[2]) +
                      cuda::std::popcount(masks[3] & ~wb[3]);
    if (new_a == 0 || new_b == 0) {
        return true;
    }

    const int pop_a = cuda::std::popcount(wa[0]) + cuda::std::popcount(wa[1]) +
                      cuda::std::popcount(wa[2]) + cuda::std::popcount(wa[3] & ~flag);
    const int pop_b = cuda::std::popcount(wb[0]) + cuda::std::popcount(wb[1]) +
                      cuda::std::popcount(wb[2]) + cuda::std::popcount(wb[3] & ~flag);

    if constexpr (Config::spillLevels == 0) {
        const bool pick_a = (pop_a + 2 * new_a) <= (pop_b + 2 * new_b);
        uint64_t* words = pick_a ? words_a : words_b;
        const uint64_t* w = pick_a ? wa : wb;
        _Pragma("unroll")
        for (uint32_t i = 0; i < 4; ++i) {
            if ((masks[i] & ~w[i]) != 0) {
                atomicOrWord(&words[i], masks[i]);
            }
        }
        return true;
    }

    const bool full_a = (wa[3] & flag) != 0;
    const bool full_b = (wb[3] & flag) != 0;
    const bool ok_a = !full_a && (pop_a < shard_cap_bits);
    const bool ok_b = !full_b && (pop_b < shard_cap_bits);

    if (!ok_a && !ok_b) {
        if (!full_a) {
            atomicOrWord(&words_a[3], flag);
        }
        if (!full_b) {
            atomicOrWord(&words_b[3], flag);
        }
        return false;
    }

    const bool prefer_a = ok_a && (!ok_b || (pop_a + 2 * new_a) <= (pop_b + 2 * new_b));
    if (prefer_a) {
        if (apply_run_loaded<Config>(words_a, wa, masks, shard_ceiling)) {
            return true;
        }
        if (ok_b && apply_run_loaded<Config>(words_b, wb, masks, shard_ceiling)) {
            return true;
        }
        if (!full_b) {
            atomicOrWord(&words_b[3], flag);
        }
        return false;
    } else {
        if (apply_run_loaded<Config>(words_b, wb, masks, shard_ceiling)) {
            return true;
        }
        if (ok_a && apply_run_loaded<Config>(words_a, wa, masks, shard_ceiling)) {
            return true;
        }
        if (!full_a) {
            atomicOrWord(&words_a[3], flag);
        }
        return false;
    }
}

/// @brief @ref apply_run_two_choice for wide shards (@ref Config::wideShards): the same steps
/// over the words of every filter block of the shard.
template <typename Config>
    requires Config::wideShards
__device__ __forceinline__ bool apply_run_two_choice(
    filter_block<Config>* shards,
    uint64_t shard_a,
    uint64_t shard_b,
    const uint64_t* masks,
    int shard_cap_bits,
    int shard_ceiling
) {
    uint64_t any_mask = 0;
    _Pragma("unroll")
    for (uint32_t i = 0; i < Config::shardWords; ++i) {
        any_mask |= masks[i];
    }
    if (any_mask == 0) {
        return true;
    }
    uint64_t* words_a = shards[shard_a].words;
    uint64_t* words_b = shards[shard_b].words;
    uint64_t wa[Config::shardWords];
    uint64_t wb[Config::shardWords];
    load_shard_words_coherent<Config>(words_a, wa);
    load_shard_words_coherent<Config>(words_b, wb);

    int new_a = 0;
    int new_b = 0;
    _Pragma("unroll")
    for (uint32_t i = 0; i < Config::shardWords; ++i) {
        new_a += cuda::std::popcount(masks[i] & ~wa[i]);
        new_b += cuda::std::popcount(masks[i] & ~wb[i]);
    }
    if (new_a == 0 || new_b == 0) {
        return true;
    }

    const int pop_a = shard_words_popcount<Config>(wa);
    const int pop_b = shard_words_popcount<Config>(wb);

    if constexpr (Config::spillLevels == 0) {
        const bool pick_a = (pop_a + 2 * new_a) <= (pop_b + 2 * new_b);
        uint64_t* words = pick_a ? words_a : words_b;
        const uint64_t* w = pick_a ? wa : wb;
        _Pragma("unroll")
        for (uint32_t i = 0; i < Config::shardWords; ++i) {
            if ((masks[i] & ~w[i]) != 0) {
                atomicOrWord(&words[i], masks[i]);
            }
        }
        return true;
    }

    const bool full_a = shard_words_full<Config>(wa);
    const bool full_b = shard_words_full<Config>(wb);
    const bool ok_a = !full_a && (pop_a < shard_cap_bits);
    const bool ok_b = !full_b && (pop_b < shard_cap_bits);

    if (!ok_a && !ok_b) {
        if (!full_a) {
            flag_shard_full<Config>(words_a);
        }
        if (!full_b) {
            flag_shard_full<Config>(words_b);
        }
        return false;
    }

    const bool prefer_a = ok_a && (!ok_b || (pop_a + 2 * new_a) <= (pop_b + 2 * new_b));
    if (prefer_a) {
        if (apply_run_loaded<Config>(words_a, wa, masks, shard_ceiling)) {
            return true;
        }
        if (ok_b && apply_run_loaded<Config>(words_b, wb, masks, shard_ceiling)) {
            return true;
        }
        if (!full_b) {
            flag_shard_full<Config>(words_b);
        }
        return false;
    } else {
        if (apply_run_loaded<Config>(words_b, wb, masks, shard_ceiling)) {
            return true;
        }
        if (ok_a && apply_run_loaded<Config>(words_a, wa, masks, shard_ceiling)) {
            return true;
        }
        if (!full_a) {
            flag_shard_full<Config>(words_a);
        }
        return false;
    }
}

/**
 * @brief Shared memory in which the lanes of a warp accumulate the per-run Bloom masks of
 * one shard.
 *
 * Each run slot holds one target shard, a bank-skewed array of 32-bit mask words, 8 rows
 * per filter block (zero bank conflicts during apply_run loads and 8-way bank spread
 * during shared atomicOr accumulation), and a per-slot refusal flag. Wide shards hold
 * fewer runs, which keeps the block at 17-21 KB across 8 warps either way.
 */
template <typename Config>
struct RunQueue {
    static constexpr uint32_t capacity = Config::wideShards ? 32 : (Config::twoChoice ? 36 : 48);
    static constexpr uint32_t maskStride = capacity + 1;
    static constexpr uint32_t maskRows = 2 * Config::shardWords;
    uint64_t shard[capacity];
    uint64_t alt_shard[Config::twoChoice ? capacity : 1];
    uint32_t masks32[maskRows][maskStride];
    uint32_t refused[capacity];
};

/**
 * @brief Shared scratch space for insert kernels: anchor ranks and warp run queues have
 * disjoint lifetimes within each spill pass, keeping shared memory around 16-17 KB/block.
 */
template <typename Config, uint32_t k_stride>
union InsertScratch {
    BlockAnchorRanks<Config, k_stride> anchor_ranks;
    RunQueue<Config> run_queues[Config::cudaBlockSize / 32];
};

/// @brief Sets the Bloom bit(s) of one s-mer directly in a warp run slot via shared atomicOr.
template <typename Config, uint32_t Rows, uint32_t MaskStride>
__device__ __forceinline__ void set_smer_bits_smem(
    uint32_t (&masks32)[Rows][MaskStride],
    uint32_t slot,
    typename filter_block<Config>::smer_key key
) {
    using block = filter_block<Config>;
    // First mask row of the filter block that holds the s-mer.
    const uint32_t base = 2u * Config::blockWordCount * block::smerBlock(key);
    if constexpr (Config::hashCount == 1) {
        const uint32_t addr = block::template sectorizedBitAddress<0>(key);
        atomicOr(&masks32[base + (addr >> 5)][slot], uint32_t{1} << (addr & 31u));
    } else if constexpr (Config::hashCount == 2) {
        const uint32_t a0 = block::template sectorizedBitAddress<0>(key);
        const uint32_t a1 = block::template sectorizedBitAddress<1>(key);
        atomicOr(&masks32[base + (a0 >> 5)][slot], uint32_t{1} << (a0 & 31u));
        atomicOr(&masks32[base + 4u + (a1 >> 5)][slot], uint32_t{1} << (a1 & 31u));
    } else if constexpr (Config::hashCount == 3) {
        const uint32_t a0 = block::template sectorizedBitAddress<0>(key);
        const uint32_t a1 = block::template sectorizedBitAddress<1>(key);
        const uint32_t a2 = block::template sectorizedBitAddress<2>(key);
        atomicOr(&masks32[base + (a0 >> 5)][slot], uint32_t{1} << (a0 & 31u));
        atomicOr(&masks32[base + 4u + (a1 >> 5)][slot], uint32_t{1} << (a1 & 31u));
        atomicOr(&masks32[base + (a2 >> 5)][slot], uint32_t{1} << (a2 & 31u));
    } else {
        forEachHashIndex<Config>(
            [&]<uint64_t HashIndex>(std::integral_constant<uint64_t, HashIndex>) {
                constexpr uint32_t word64 =
                    static_cast<uint32_t>(HashIndex % Config::blockWordCount);
                const uint32_t bit64 = block::template sectorizedBitAddress<HashIndex>(key);
                atomicOr(
                    &masks32[base + word64 * 2u + (bit64 >> 5)][slot], uint32_t{1} << (bit64 & 31u)
                );
            }
        );
    }
}

/**
 * @brief Inserts the k-mers of @p todo into their @p targets, one run per target change.
 *
 * Consecutive valid k-mers across the warp targeting the same shard share a single run slot
 * in @p queue. Each k-mer that continues into its right neighbour sets only its own leading
 * s-mer via shared-memory @c atomicOr; only the last k-mer of a run sets the remaining
 * @c findereSpan - 1 tail s-mers. Each slot is then applied once via @ref apply_run.
 *
 * @return The k-mers of @p todo whose run was refused.
 */
template <typename Config, uint32_t k_stride, bool TwoChoicePass = false>
__device__ __forceinline__ uint32_t insert_runs(
    filter_block<Config>* shards,
    const uint64_t* targets,
    const SmerKeyWindow<Config, k_stride>& smer_keys,
    uint32_t todo,
    RunQueue<Config>& queue,
    int shard_ceiling = static_cast<int>(Config::shardCapBits + 16u * Config::shardBlocks),
    const uint64_t* alt_targets = nullptr,
    int shard_cap_bits = static_cast<int>(Config::shardCapBits)
) {
    constexpr uint32_t full_warp = 0xFFFFFFFFu;
    constexpr uint32_t span = Config::findereSpan;
    constexpr uint32_t queue_cap = RunQueue<Config>::capacity;
    const uint32_t lane = threadIdx.x & 31u;

    const uint64_t prev_lane_last = __shfl_up_sync(full_warp, targets[k_stride - 1], 1);
    const uint64_t next_lane_first = __shfl_down_sync(full_warp, targets[0], 1);
    uint64_t prev_lane_last_alt = kNoShard;
    uint64_t next_lane_first_alt = kNoShard;
    if constexpr (TwoChoicePass) {
        prev_lane_last_alt = __shfl_up_sync(full_warp, alt_targets[k_stride - 1], 1);
        next_lane_first_alt = __shfl_down_sync(full_warp, alt_targets[0], 1);
    }

    uint32_t starts_mask = 0;
    uint32_t continues_mask = 0;
    uint32_t n_starts = 0;
    _Pragma("unroll")
    for (uint32_t s = 0; s < k_stride; ++s) {
        if ((todo & (1u << s)) != 0u) {
            const uint64_t left_t =
                (s == 0u) ? ((lane > 0u) ? prev_lane_last : kNoShard) : targets[s - 1];
            const uint64_t right_t =
                (s + 1u < k_stride) ? targets[s + 1] : ((lane < 31u) ? next_lane_first : kNoShard);
            bool same_left = (targets[s] == left_t);
            bool same_right = (targets[s] == right_t);
            if constexpr (TwoChoicePass) {
                const uint64_t left_alt =
                    (s == 0u) ? ((lane > 0u) ? prev_lane_last_alt : kNoShard) : alt_targets[s - 1];
                const uint64_t right_alt = (s + 1u < k_stride)
                                               ? alt_targets[s + 1]
                                               : ((lane < 31u) ? next_lane_first_alt : kNoShard);
                same_left = same_left && (alt_targets[s] == left_alt);
                same_right = same_right && (alt_targets[s] == right_alt);
            }
            if (!same_left) {
                starts_mask |= 1u << s;
                ++n_starts;
            }
            if (same_right) {
                continues_mask |= 1u << s;
            }
        }
    }

    // Exclusive warp prefix sum of n_starts gives the first run index started by this lane.
    uint32_t inclusive = n_starts;
    _Pragma("unroll")
    for (uint32_t offset = 1u; offset < 32u; offset <<= 1u) {
        const uint32_t up = __shfl_up_sync(full_warp, inclusive, offset);
        if (lane >= offset) {
            inclusive += up;
        }
    }
    const uint32_t total_runs = __shfl_sync(full_warp, inclusive, 31);
    if (total_runs == 0u) {
        return 0u;
    }

    // Every valid k-mer s gets its exact warp-wide run index in [0, total_runs).
    uint32_t cur_slot = (inclusive - n_starts) - 1u;
    uint32_t packed_slots = 0u;
    _Pragma("unroll")
    for (uint32_t s = 0; s < k_stride; ++s) {
        if ((starts_mask & (1u << s)) != 0u) {
            ++cur_slot;
        }
        packed_slots |= (cur_slot & 0xFFu) << (8u * s);
    }

    // Apply up to queue_cap runs in one loop-free pass so targets[0..3] and
    // smer_keys die before apply_run (zero register spills). Any k-mer whose run index
    // exceeds capacity (rare outside random stress tests) is returned to the caller's
    // retry loop to run on the next iteration.
    const uint32_t batch_count = min(queue_cap, total_runs);

    for (uint32_t entry = lane; entry < batch_count; entry += 32u) {
        _Pragma("unroll")
        for (uint32_t w = 0; w < RunQueue<Config>::maskRows; ++w) {
            queue.masks32[w][entry] = 0u;
        }
        queue.refused[entry] = 0u;
    }
    _Pragma("unroll")
    for (uint32_t s = 0; s < k_stride; ++s) {
        if ((starts_mask & (1u << s)) != 0u) {
            const uint32_t slot = (packed_slots >> (8u * s)) & 0xFFu;
            if (slot < queue_cap) {
                queue.shard[slot] = targets[s];
                if constexpr (TwoChoicePass) {
                    queue.alt_shard[slot] = alt_targets[s];
                }
            }
        }
    }
    __syncwarp();

    // Every valid k-mer in this batch sets its own leading s-mer.
    _Pragma("unroll")
    for (uint32_t s = 0; s < k_stride; ++s) {
        if ((todo & (1u << s)) != 0u) {
            const uint32_t slot = (packed_slots >> (8u * s)) & 0xFFu;
            if (slot < queue_cap) {
                set_smer_bits_smem<Config>(queue.masks32, slot, smer_keys[s]);
            }
        }
    }
    // Only k-mers that end a run (~28% of lanes) need their remaining span - 1 tail s-mers.
    const uint32_t ends = todo & ~continues_mask;
    if (ends != 0u) {
        const uint32_t e0 = static_cast<uint32_t>(__ffs(ends) - 1);
        const uint32_t slot_e0 = (packed_slots >> (8u * e0)) & 0xFFu;
        const bool e0_in_batch = slot_e0 < queue_cap;
        const uint32_t rem_ends = ends & (ends - 1u);
        _Pragma("unroll")
        for (uint32_t p = 1u; p < span + k_stride - 1u; ++p) {
            const bool need_e0 = e0_in_batch && (p > e0) && (p < e0 + span);
            if (need_e0 || rem_ends != 0u) {
                const auto key = smer_keys[p];
                if (need_e0) {
                    set_smer_bits_smem<Config>(queue.masks32, slot_e0, key);
                }
                if (rem_ends != 0u) {
                    _Pragma("unroll")
                    for (uint32_t s = 1u; s < k_stride; ++s) {
                        if ((rem_ends & (1u << s)) != 0u && p > s && p < s + span) {
                            const uint32_t slot = (packed_slots >> (8u * s)) & 0xFFu;
                            if (slot < queue_cap) {
                                set_smer_bits_smem<Config>(queue.masks32, slot, key);
                            }
                        }
                    }
                }
            }
        }
    }
    __syncwarp();

    for (uint32_t entry = lane; entry < batch_count; entry += 32u) {
        uint64_t masks[Config::shardWords];
        _Pragma("unroll")
        for (uint32_t w = 0; w < Config::shardWords; ++w) {
            const uint64_t lo = queue.masks32[2u * w][entry];
            const uint64_t hi = queue.masks32[2u * w + 1u][entry];
            masks[w] = lo | (hi << 32);
        }
        bool ok;
        if constexpr (TwoChoicePass) {
            ok = apply_run_two_choice<Config>(
                shards, queue.shard[entry], queue.alt_shard[entry], masks, shard_cap_bits,
                shard_ceiling
            );
        } else {
            ok = apply_run<Config>(shards, queue.shard[entry], masks, shard_ceiling);
        }
        if (!ok) {
            queue.refused[entry] = 1u;
        }
    }
    __syncwarp();

    uint32_t retry = 0u;
    _Pragma("unroll")
    for (uint32_t s = 0; s < k_stride; ++s) {
        if ((todo & (1u << s)) != 0u) {
            const uint32_t slot = (packed_slots >> (8u * s)) & 0xFFu;
            if (slot >= queue_cap || queue.refused[slot] != 0u) {
                retry |= 1u << s;
            }
        }
    }
    return retry;
}

/**
 * @brief Shared insert path after a block symbol tile has been prepared.
 *
 * Each thread inserts @p k_stride consecutive k-mers into the shards
 * @ref insert_shard_index picks. A refused run flags its shard, so its k-mers go one
 * level further down their spill chain on the next pass; the last level takes any run,
 * so @ref Config::spillLevels further passes place every k-mer. Refusals are rare, so a
 * pass packs and hashes its k-mers again rather than keeping them live.
 * Used by both byte-sequence and dense-packed symbol kernels. Every thread of the block
 * must call this together.
 */
template <typename Config, uint32_t k_stride, typename TileElem>
__device__ __forceinline__ void insert_kmers_from_symbol_tile(
    const TileElem* sequence_tile,
    uint32_t block_kmers,
    bool block_all_valid,
    filter_block<Config>* shards,
    uint64_t num_shards,
    InsertScratch<Config, k_stride>& scratch,
    int shard_cap_bits = static_cast<int>(Config::shardCapBits),
    int shard_ceiling = static_cast<int>(Config::shardCapBits + 16u * Config::shardBlocks)
) {
    // Lanes past the block's k-mers insert nothing but still join the warp collectives.
    const uint32_t thread_offset = threadIdx.x * k_stride;
    uint32_t todo = build_stride_kmer_valid_mask<k_stride, Config>(
        thread_offset, block_kmers, block_all_valid, sequence_tile
    );

    // For spilling inserts (DRAM/CAS-bound), warp-local shuffle anchor ranking eliminates all
    // block barriers after tile prep so warps finish and retry independently.
    constexpr bool use_warp_insert_anchors = (Config::spillLevels > 0) && (k_stride == 4) &&
                                             (Config::anchorSpan >= 8) &&
                                             (Config::anchorSpan <= 96);

    bool first_pass = true;
    while (true) {
        uint64_t targets[k_stride];
        uint64_t alt_targets[Config::twoChoice ? k_stride : 1];
        uint32_t packed_anchor_offsets = 0;
        SmerKeyWindow<Config, k_stride> smer_keys;
        {
            packed_kmer_t<Config> kmers[k_stride];
            pack_consecutive_kmers_from_tile<Config, k_stride>(sequence_tile, thread_offset, kmers);
            uint32_t anchor_offsets_arr[k_stride];
            packed_kmer_t<Config> rc_first{};
            packed_kmer_t<Config> rc_last{};
            if constexpr (use_warp_insert_anchors) {
                warp_consecutive_kmer_anchor_offsets<Config, k_stride>(
                    kmers, sequence_tile, anchor_offsets_arr, &rc_first, &rc_last
                );
            } else {
                const auto own_head = rank_block_anchors<Config, k_stride>(
                    kmers[0], sequence_tile, scratch.anchor_ranks
                );
                consecutive_kmer_anchor_offsets<Config, k_stride>(
                    own_head, kmers, anchor_offsets_arr, scratch.anchor_ranks, &rc_first, &rc_last
                );
            }
            packed_kmer_t<Config> rc_cur = rc_first;
            _Pragma("unroll")
            for (uint32_t s = 0; s < k_stride; ++s) {
                if constexpr (Config::canonical) {
                    if (s > 0u) {
                        rc_cur = slide_reverse_complement_dna<Config::k>(
                            rc_cur, packed_kmer_low_u64(kmers[s])
                        );
                    }
                }
                packed_anchor_offsets |= (anchor_offsets_arr[s] & 0xFFu) << (8u * s);
                const uint32_t off =
                    sampled_window_offset<Config, Config::m>(anchor_offsets_arr[s]);
                const uint64_t mmer = extract_canonical_subwindow_from_rc<Config, Config::m>(
                    kmers[s], rc_cur, off
                );
                targets[s] = filter_ref<Config>::canonical_mmer_shard_index(mmer, num_shards);
                if constexpr (Config::twoChoice) {
                    alt_targets[s] =
                        filter_ref<Config>::canonical_mmer_alt_shard_index(mmer, num_shards);
                }
            }
            consecutive_kmer_smer_keys<Config, k_stride>(kmers, smer_keys, &rc_first, &rc_last);
        }
        if constexpr (!use_warp_insert_anchors) {
            // Every thread has finished reading scratch.anchor_ranks; reuse it as run_queues.
            __syncthreads();
        }

        if constexpr (Config::twoChoice) {
            if (first_pass) {
                _Pragma("unroll")
                for (uint32_t s = 0; s < k_stride; ++s) {
                    if ((todo & (1u << s)) == 0) {
                        targets[s] = kNoShard;
                        alt_targets[s] = kNoShard;
                    }
                }
                todo = insert_runs<Config, k_stride, true>(
                    shards,
                    targets,
                    smer_keys,
                    todo,
                    scratch.run_queues[threadIdx.x / 32u],
                    shard_ceiling,
                    alt_targets,
                    shard_cap_bits
                );
                first_pass = false;
            } else {
                _Pragma("unroll")
                for (uint32_t s = 0; s < k_stride; ++s) {
                    if ((todo & (1u << s)) == 0) {
                        targets[s] = kNoShard;
                    } else {
                        targets[s] = insert_shard_index_two_choice<Config>(
                            shards,
                            num_shards,
                            targets[s],
                            alt_targets[s],
                            sequence_tile,
                            thread_offset + s,
                            (packed_anchor_offsets >> (8u * s)) & 0xFFu,
                            smer_keys,
                            s,
                            shard_cap_bits
                        );
                    }
                }
                todo = insert_runs<Config, k_stride, false>(
                    shards,
                    targets,
                    smer_keys,
                    todo,
                    scratch.run_queues[threadIdx.x / 32u],
                    shard_ceiling
                );
            }
        } else {
            if constexpr (Config::spillLevels > 0) {
                bool primary_open = false;
                _Pragma("unroll")
                for (uint32_t s = 0; s < k_stride; ++s) {
                    if ((todo & (1u << s)) == 0) {
                        targets[s] = kNoShard;
                        primary_open = false;
                    } else {
                        const uint64_t primary = targets[s];
                        if (s > 0 && primary_open && primary == (targets[s - 1] & ~kUncappedShard)) {
                            targets[s] = targets[s - 1];
                        } else {
                            targets[s] = insert_shard_index<Config>(
                                shards,
                                num_shards,
                                primary,
                                sequence_tile,
                                thread_offset + s,
                                (packed_anchor_offsets >> (8u * s)) & 0xFFu,
                                smer_keys,
                                s,
                                primary_open,
                                shard_cap_bits
                            );
                        }
                    }
                }
            } else {
                _Pragma("unroll")
                for (uint32_t s = 0; s < k_stride; ++s) {
                    targets[s] = ((todo & (1u << s)) == 0) ? kNoShard : (targets[s] | kUncappedShard);
                }
            }
            todo = insert_runs<Config, k_stride, false>(
                shards,
                targets,
                smer_keys,
                todo,
                scratch.run_queues[threadIdx.x / 32u],
                shard_ceiling
            );
        }
        if constexpr (use_warp_insert_anchors) {
            if (!__any_sync(0xFFFFFFFFu, todo != 0)) {
                break;
            }
        } else {
            if (!__syncthreads_or(todo != 0)) {
                break;
            }
        }
    }
}

template <typename Config, typename QuerySink>
__device__ __forceinline__ void contains_sequence_kmers_impl(
    const char* sequence,
    uint64_t num_kmers,
    const filter_block<Config>* shards,
    uint64_t num_shards,
    QuerySink& sink
) {
    constexpr uint32_t k_stride = kContainsSequenceStride;

    __shared__ BlockAnchorRanks<Config, k_stride> anchor_ranks;

    const uint64_t block_start_kmer =
        static_cast<uint64_t>(blockIdx.x) * Config::cudaBlockSize * k_stride;
    if (block_start_kmer >= num_kmers) {
        return;
    }

    const uint64_t block_kmers =
        min(Config::cudaBlockSize * k_stride, num_kmers - block_start_kmer);

    if constexpr (kUsePackedDnaCellTile<Config>) {
        __shared__ uint32_t
            sequence_cells[packed_dna_tile_cells<Config>(Config::cudaBlockSize * k_stride)];
        const bool block_all_valid = prepare_packed_dna_cell_tile<Config>(
            sequence, block_start_kmer, block_kmers, sequence_cells
        );
        contains_kmers_from_symbol_tile<Config, k_stride>(
            sequence_cells,
            block_start_kmer,
            block_kmers,
            block_all_valid,
            shards,
            num_shards,
            sink,
            anchor_ranks
        );
    } else {
        __shared__ alignas(4)
            uint8_t sequence_tile[symbol_tile_bytes<Config>(Config::cudaBlockSize * k_stride)];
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
            sink,
            anchor_ranks
        );
    }
}

/// @brief Target resident threads per SM for query kernels.
/// H <= 2 uses packed 3-6 word s-mer windows and fits in 40 regs (6 blocks/SM on sm_80+);
/// H > 2 holds wider unpacked s-mer windows and avoids local spills at 4 blocks/SM (64 regs).
template <typename Config>
inline constexpr uint32_t kContainsTargetThreadsPerSM =
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    1024u;
#else
    (Config::hashCount <= 2 && Config::findereSpan <= 16) ? 1536u : 1024u;
#endif

template <typename Config>
inline constexpr uint32_t kContainsMinBlocksPerSM =
    (kContainsTargetThreadsPerSM<Config> + Config::cudaBlockSize - 1u) / Config::cudaBlockSize;

/// @brief Target resident threads per SM for insert kernels.
/// For H <= 2: Hopper (sm_90) peaks at 6 blocks/SM (256 KB L1/smem); Ampere/Blackwell peak
/// at 5 blocks/SM with zero spills; Turing (sm_75), H > 2, and wide findere spans cap at 4
/// blocks/SM.
template <typename Config>
inline constexpr uint32_t kInsertTargetThreadsPerSM =
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    (Config::hashCount <= 2 && Config::findereSpan <= 16) ? 1536u : 1024u;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    1024u;
#else
        (Config::hashCount <= 2 && Config::findereSpan <= 16) ? 1280u : 1024u;
#endif

/// @brief Target resident threads per SM for wide-shard insert kernels. A run keeps eight
/// shard words and eight mask words live, sixteen shard words with two choices, which
/// takes the 80 regs of 3 blocks/SM; Hopper (sm_90) is faster at 4 blocks/SM with a few
/// spilled bytes unless there are two choices.
template <typename Config>
inline constexpr uint32_t kWideInsertTargetThreadsPerSM =
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    Config::twoChoice ? 768u : 1024u;
#else
    768u;
#endif

template <typename Config>
inline constexpr uint32_t kInsertThreadsPerSM =
    Config::wideShards ? kWideInsertTargetThreadsPerSM<Config> : kInsertTargetThreadsPerSM<Config>;

template <typename Config>
inline constexpr uint32_t kInsertMinBlocksPerSM =
    (kInsertThreadsPerSM<Config> + Config::cudaBlockSize - 1u) / Config::cudaBlockSize;

/**
 * @brief Query kernel: one byte per k-mer (1 = present, 0 = absent or invalid).
 *
 * Threads stride @c kContainsSequenceStride k-mers and each lane loads its own shard.
 */
template <typename Config>
__global__
__launch_bounds__(Config::cudaBlockSize, kContainsMinBlocksPerSM<Config>) void contains_sequence_kmers_kernel(
    const char* sequence,
    uint64_t num_kmers,
    const filter_block<Config>* shards,
    uint64_t num_shards,
    uint8_t* output
) {
    ByteQuerySink sink{output};
    contains_sequence_kmers_impl<Config>(sequence, num_kmers, shards, num_shards, sink);
}

/**
 * @brief Query kernel: 1 bit per k-mer packed LSB-first into @c uint32_t words.
 */
template <typename Config>
__global__
__launch_bounds__(Config::cudaBlockSize, kContainsMinBlocksPerSM<Config>) void contains_sequence_kmers_bitpacked_kernel(
    const char* sequence,
    uint64_t num_kmers,
    const filter_block<Config>* shards,
    uint64_t num_shards,
    uint32_t* bit_output
) {
    BitPackedQuerySink sink{bit_output, num_kmers};
    contains_sequence_kmers_impl<Config>(sequence, num_kmers, shards, num_shards, sink);
}

/**
 * @brief Fused query + popcount kernel: accumulates total positive k-mers into @p total_hits_out.
 */
template <typename Config>
__global__
__launch_bounds__(Config::cudaBlockSize, kContainsMinBlocksPerSM<Config>) void count_contains_sequence_kmers_kernel(
    const char* sequence,
    uint64_t num_kmers,
    const filter_block<Config>* shards,
    uint64_t num_shards,
    uint64_t* total_hits_out
) {
    CountQuerySink sink{total_hits_out};
    contains_sequence_kmers_impl<Config>(sequence, num_kmers, shards, num_shards, sink);
}

/**
 * @brief Insert kernel: sectorized Bloom updates grouped by minimizer shard.
 *
 * Threads stride @c kInsertSequenceStride k-mers, consecutive k-mers targeting the same
 * shard in a warp are applied as one run.
 */
template <typename Config>
__global__
__launch_bounds__(Config::cudaBlockSize, kInsertMinBlocksPerSM<Config>) void insert_sequence_kmers_kernel(
    const char* sequence,
    uint64_t num_kmers,
    filter_block<Config>* shards,
    uint64_t num_shards,
    int shard_cap_bits = static_cast<int>(Config::shardCapBits),
    int shard_ceiling = static_cast<int>(Config::shardCapBits + 16u * Config::shardBlocks)
) {
    constexpr uint32_t k_stride = kInsertSequenceStride;

    __shared__ InsertScratch<Config, k_stride> scratch;

    const uint64_t block_start_kmer =
        static_cast<uint64_t>(blockIdx.x) * Config::cudaBlockSize * k_stride;
    if (block_start_kmer >= num_kmers) {
        return;
    }

    const uint32_t block_kmers = static_cast<uint32_t>(
        min(static_cast<uint64_t>(Config::cudaBlockSize * k_stride), num_kmers - block_start_kmer)
    );

    if constexpr (kUsePackedDnaCellTile<Config>) {
        __shared__ uint32_t
            sequence_cells[packed_dna_tile_cells<Config>(Config::cudaBlockSize * k_stride)];
        const bool block_all_valid = prepare_packed_dna_cell_tile<Config>(
            sequence, block_start_kmer, block_kmers, sequence_cells
        );
        insert_kmers_from_symbol_tile<Config, k_stride>(
            sequence_cells,
            block_kmers,
            block_all_valid,
            shards,
            num_shards,
            scratch,
            shard_cap_bits,
            shard_ceiling
        );
    } else {
        __shared__ alignas(4)
            uint8_t sequence_tile[symbol_tile_bytes<Config>(Config::cudaBlockSize * k_stride)];
        const bool block_all_valid = prepare_sequence_hash_tiles<Config>(
            sequence, block_start_kmer, block_kmers, sequence_tile
        );
        insert_kmers_from_symbol_tile<Config, k_stride>(
            sequence_tile,
            block_kmers,
            block_all_valid,
            shards,
            num_shards,
            scratch,
            shard_cap_bits,
            shard_ceiling
        );
    }
}

/// @brief Shared memory of a dense-packed query kernel: its words are decoded before any
/// anchor is ranked.
template <typename Config, uint32_t k_stride, uint64_t word_capacity>
union DenseQueryScratch {
    uint64_t words[word_capacity];
    BlockAnchorRanks<Config, k_stride> anchor_ranks;
};

/// @brief Shared memory of a dense-packed insert kernel: its words are decoded before any
/// anchor is ranked, then reused for warp run queues.
template <typename Config, uint32_t k_stride, uint64_t word_capacity>
union DenseInsertScratch {
    uint64_t words[word_capacity];
    InsertScratch<Config, k_stride> insert;
};

/**
 * @brief Query kernel for a dense packed symbol buffer (@ref DensePackedKmerInput).
 */
template <typename Config>
__global__
__launch_bounds__(Config::cudaBlockSize, kContainsMinBlocksPerSM<Config>) void contains_dense_packed_kmers_kernel(
    const uint64_t* words,
    uint64_t num_kmers,
    const filter_block<Config>* shards,
    uint64_t num_shards,
    uint8_t* output
) {
    constexpr uint32_t k_stride = kContainsSequenceStride;
    constexpr uint64_t word_tile_capacity = dense_packed_query_word_tile_capacity<Config>();

    __shared__ alignas(4)
        uint8_t sequence_tile[symbol_tile_bytes<Config>(Config::cudaBlockSize * k_stride)];
    __shared__ DenseQueryScratch<Config, k_stride, word_tile_capacity> scratch;

    const uint64_t block_start_kmer =
        static_cast<uint64_t>(blockIdx.x) * Config::cudaBlockSize * k_stride;
    if (block_start_kmer >= num_kmers) {
        return;
    }

    const uint64_t block_kmers =
        min(Config::cudaBlockSize * k_stride, num_kmers - block_start_kmer);

    const bool block_all_valid = prepare_dense_packed_tiles<Config>(
        words, block_start_kmer, block_kmers, scratch.words, sequence_tile
    );

    ByteQuerySink sink{output};
    contains_kmers_from_symbol_tile<Config, k_stride>(
        sequence_tile,
        block_start_kmer,
        block_kmers,
        block_all_valid,
        shards,
        num_shards,
        sink,
        scratch.anchor_ranks
    );
}

/**
 * @brief Insert kernel for a dense packed symbol buffer (@ref DensePackedKmerInput).
 */
template <typename Config>
__global__
__launch_bounds__(Config::cudaBlockSize, kInsertMinBlocksPerSM<Config>) void insert_dense_packed_kmers_kernel(
    const uint64_t* words,
    uint64_t num_kmers,
    filter_block<Config>* shards,
    uint64_t num_shards,
    int shard_cap_bits = static_cast<int>(Config::shardCapBits),
    int shard_ceiling = static_cast<int>(Config::shardCapBits + 16u * Config::shardBlocks)
) {
    constexpr uint32_t k_stride = kInsertSequenceStride;
    constexpr uint64_t word_tile_capacity = dense_packed_insert_word_tile_capacity<Config>();

    __shared__ alignas(4)
        uint8_t sequence_tile[symbol_tile_bytes<Config>(Config::cudaBlockSize * k_stride)];
    __shared__ DenseInsertScratch<Config, k_stride, word_tile_capacity> scratch;

    const uint64_t block_start_kmer =
        static_cast<uint64_t>(blockIdx.x) * Config::cudaBlockSize * k_stride;
    if (block_start_kmer >= num_kmers) {
        return;
    }

    const uint32_t block_kmers = static_cast<uint32_t>(
        min(static_cast<uint64_t>(Config::cudaBlockSize * k_stride), num_kmers - block_start_kmer)
    );

    const bool block_all_valid = prepare_dense_packed_tiles<Config>(
        words, block_start_kmer, block_kmers, scratch.words, sequence_tile
    );

    insert_kmers_from_symbol_tile<Config, k_stride>(
        sequence_tile,
        block_kmers,
        block_all_valid,
        shards,
        num_shards,
        scratch.insert,
        shard_cap_bits,
        shard_ceiling
    );
}

}  // namespace cusbf::detail
