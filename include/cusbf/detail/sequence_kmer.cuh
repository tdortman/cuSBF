#pragma once

#include <cuda_runtime.h>

#include <cub/warp/warp_reduce.cuh>

#include <cstdint>

#include <cusbf/config.cuh>
#include <cusbf/detail/filter_common.cuh>
#include <cusbf/detail/filter_impl.cuh>
#include <cusbf/device_span.cuh>
#include <cusbf/hashutil.cuh>
#include <cusbf/helpers.cuh>

namespace cusbf::detail {

/**
 * @brief Device-side view of an encoded sequence for k-mer / s-mer counting.
 */
template <typename Config>
struct SequenceKmerInput {
    /// Encoded sequence bytes (@ref Config::symbolWidth per symbol).
    device_span<const char> sequence;

    /// @brief Number of k-mer windows in @ref sequence.
    [[nodiscard]] constexpr __host__ __device__ uint64_t kmerCount() const {
        const uint64_t symbols = sequence.size() / Config::symbolWidth;
        return symbols < Config::k ? 0 : (symbols - Config::k + 1);
    }

    /// @brief Number of s-mer windows in @ref sequence.
    [[nodiscard]] constexpr __host__ __device__ uint64_t smerCount() const {
        const uint64_t symbols = sequence.size() / Config::symbolWidth;
        return symbols < Config::s ? 0 : (symbols - Config::s + 1);
    }
};

/// @brief Minimum minimizer hash over all @c m-mers in a packed k-mer.
template <typename Config>
[[nodiscard]] __device__ __forceinline__ uint64_t packed_kmer_minimizer_hash(uint64_t packed_kmer) {
    uint64_t minimizer_hash = kInvalidHash;
    _Pragma("unroll")
    for (uint64_t offset = 0; offset < Config::minimizerSpan; ++offset) {
        const uint64_t packed_mmer =
            extractPackedSubwindow<Config, Config::m, Config::k>(packed_kmer, offset);
        minimizer_hash = min(minimizer_hash, minimizer_hash64(packed_mmer));
    }
    return minimizer_hash;
}

/// @brief Bloom hash for the s-mer at @p start within a packed k-mer.
template <typename Config>
[[nodiscard]] __device__ __forceinline__ uint64_t
packed_kmer_smer_hash(uint64_t packed_kmer, uint64_t start) {
    const uint64_t packed_smer =
        extractPackedSubwindow<Config, Config::s, Config::k>(packed_kmer, start);
    return hash64(packed_smer);
}

/// @brief Loads four 64-bit shard words with 256-bit (sm_100+) or 128-bit vector loads.
template <typename Config>
__device__ __forceinline__ void
load_shard_words4(const filter_block<Config>* shards, uint64_t shard_index, uint64_t* w) {
#if __CUDA_ARCH__ >= 1000
    load256BitGlobalNC(shards[shard_index].words, w[0], w[1], w[2], w[3]);
#else
    load128BitGlobalNC(shards[shard_index].words + 0, w[0], w[1]);
    load128BitGlobalNC(shards[shard_index].words + 2, w[2], w[3]);
#endif
}

/// @brief Packs @c K encoded symbols from a shared-memory tile starting at @p start.
template <typename Config, uint64_t K>
__device__ __forceinline__ uint64_t pack_kmer_from_tile(const uint8_t* tile, uint64_t start) {
    uint64_t packed = 0;
    _Pragma("unroll")
    for (uint64_t i = 0; i < K; ++i) {
        packed = (packed << Config::symbolBits) | (tile[start + i] & Config::symbolMask);
    }
    return packed;
}

/// @brief Slides a packed k-mer window by one encoded base.
template <typename Config, uint64_t K>
__device__ __forceinline__ uint64_t advance_packed_kmer(uint64_t packed, uint8_t new_base) {
    return ((packed << Config::symbolBits) | (new_base & Config::symbolMask)) &
           packedWindowMask<Config, K>();
}

/// @brief Packs the @p Count consecutive k-mers starting at tile offset @p start.
template <typename Config, uint32_t Count>
__device__ __forceinline__ void
pack_consecutive_kmers_from_tile(const uint8_t* tile, uint64_t start, uint64_t* kmers) {
    kmers[0] = pack_kmer_from_tile<Config, Config::k>(tile, start);
    _Pragma("unroll")
    for (uint32_t i = 1; i < Count; ++i) {
        kmers[i] =
            advance_packed_kmer<Config, Config::k>(kmers[i - 1], tile[start + i + Config::k - 1]);
    }
}

/**
 * @brief Minimizer hashes of @p Count consecutive k-mers.
 *
 * Equal to @ref packed_kmer_minimizer_hash per k-mer, but hashes each of the
 * @c minimizerSpan + Count - 1 m-mers once and shares the minimum over the
 * m-mers that lie in every window.
 */
template <typename Config, uint32_t Count>
__device__ __forceinline__ void
consecutive_kmer_minimizer_hashes(const uint64_t* kmers, uint64_t* minimizers) {
    constexpr uint32_t span = Config::minimizerSpan;
    uint64_t h[span + Count - 1];
    _Pragma("unroll")
    for (uint32_t p = 0; p < span; ++p) {
        h[p] = minimizer_hash64(extractPackedSubwindow<Config, Config::m, Config::k>(kmers[0], p));
    }
    _Pragma("unroll")
    for (uint32_t i = 1; i < Count; ++i) {
        h[span - 1 + i] = minimizer_hash64(
            extractPackedSubwindow<Config, Config::m, Config::k>(kmers[i], span - 1)
        );
    }

    if constexpr (span >= Count) {
        // Window i covers h[i, Count - 1) + h[Count - 1, span) + h[span, span + i).
        uint64_t common = h[Count - 1];
        _Pragma("unroll")
        for (uint32_t p = Count; p < span; ++p) {
            common = min(common, h[p]);
        }
        uint64_t head[Count];
        head[Count - 1] = kInvalidHash;
        _Pragma("unroll")
        for (uint32_t i = Count - 1; i > 0; --i) {
            head[i - 1] = min(head[i], h[i - 1]);
        }
        uint64_t tail = kInvalidHash;
        _Pragma("unroll")
        for (uint32_t i = 0; i < Count; ++i) {
            if (i > 0) {
                tail = min(tail, h[span + i - 1]);
            }
            minimizers[i] = min(common, min(head[i], tail));
        }
    } else {
        _Pragma("unroll")
        for (uint32_t i = 0; i < Count; ++i) {
            minimizers[i] = kInvalidHash;
            _Pragma("unroll")
            for (uint32_t p = 0; p < span; ++p) {
                minimizers[i] = min(minimizers[i], h[i + p]);
            }
        }
    }
}

/// @brief Bloom hashes of the @c findereSpan + Count - 1 s-mers of @p Count consecutive k-mers.
template <typename Config, uint32_t Count>
__device__ __forceinline__ void
consecutive_kmer_smer_hashes(const uint64_t* kmers, uint64_t* smer_hashes) {
    constexpr uint32_t span = Config::findereSpan;
    _Pragma("unroll")
    for (uint32_t p = 0; p < span; ++p) {
        smer_hashes[p] = packed_kmer_smer_hash<Config>(kmers[0], p);
    }
    _Pragma("unroll")
    for (uint32_t i = 1; i < Count; ++i) {
        smer_hashes[span - 1 + i] = packed_kmer_smer_hash<Config>(kmers[i], span - 1);
    }
}

/// @brief True when no symbol in the k-mer window is the alphabet invalid sentinel.
template <typename Config>
__device__ __forceinline__ bool kmer_is_valid(const uint8_t* tile, uint64_t start) {
    _Pragma("unroll")
    for (uint64_t i = 0; i < Config::k; ++i) {
        if (tile[start + i] == Config::Alphabet::invalidSymbol) {
            return false;
        }
    }
    return true;
}

/**
 * @brief Encodes a block's sequence slice into @p sequence_tile and reports global validity.
 *
 * @return @c true when every encoded base in the tile is valid.
 */
template <typename Config>
__device__ __forceinline__ bool prepare_sequence_hash_tiles(
    const char* sequence,
    uint64_t block_start_kmer,
    uint64_t block_kmers,
    uint8_t* sequence_tile
) {
    const uint64_t tile_bases = block_kmers + Config::k - 1;

    bool local_invalid_base = false;
    for (uint64_t idx = threadIdx.x; idx < tile_bases; idx += Config::cudaBlockSize) {
        const uint8_t encoded_base =
            Config::Alphabet::encode(sequence + (block_start_kmer + idx) * Config::symbolWidth);
        sequence_tile[idx] = encoded_base;
        local_invalid_base |= (encoded_base == Config::Alphabet::invalidSymbol);
    }
    return __syncthreads_count(local_invalid_base) == 0;
}

/// @brief Builds the per-thread validity bitmask for strided query kernels.
template <uint32_t k_stride, typename Config>
__device__ __forceinline__ uint32_t build_stride_kmer_valid_mask(
    uint64_t thread_offset,
    uint64_t block_kmers,
    bool block_all_valid,
    const uint8_t* sequence_tile
) {
    uint32_t kmer_valid_mask = 0;
    _Pragma("unroll")
    for (uint32_t s = 0; s < k_stride; ++s) {
        if ((thread_offset + s) < block_kmers) {
            kmer_valid_mask |= (1u << s);
        }
    }

    if (!block_all_valid) {
        _Pragma("unroll")
        for (uint32_t s = 0; s < k_stride; ++s) {
            if (!(kmer_valid_mask & (1u << s))) {
                continue;
            }
            const uint64_t local_idx = thread_offset + s;
            if (!kmer_is_valid<Config>(sequence_tile, local_idx)) {
                kmer_valid_mask &= ~(1u << s);
            }
        }
    }
    return kmer_valid_mask;
}

}  // namespace cusbf::detail
