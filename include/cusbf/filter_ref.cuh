#pragma once

#include <cuda/std/bit>

#include <cstdint>

#include <cusbf/config.cuh>
#include <cusbf/detail/filter_common.cuh>
#include <cusbf/detail/filter_impl.cuh>
#include <cusbf/detail/sequence_kmer.cuh>
#include <cusbf/device_span.cuh>
#include <cusbf/hashutil.cuh>

namespace cusbf {

namespace detail {

/// @brief Lemire's fast-range map: projects a 64-bit hash uniformly onto [0, range).
/// Uses a single 32-bit multiply-high for shard counts <= 2^32 - 1 (filters up to 128 GiB).
[[nodiscard]] __host__ __device__ __forceinline__ uint64_t
fast_range(uint64_t hash, uint64_t range) noexcept {
    if (range <= 0xFFFFFFFFULL) {
#ifdef __CUDA_ARCH__
        return static_cast<uint64_t>(
            __umulhi(static_cast<uint32_t>(hash >> 32), static_cast<uint32_t>(range))
        );
#else
        return ((hash >> 32) * range) >> 32;
#endif
    }
#ifdef __CUDA_ARCH__
    return __umul64hi(hash, range);
#else
    return static_cast<uint64_t>((static_cast<unsigned __int128>(hash) * range) >> 64);
#endif
}

/// @brief Collapses a 64-bit or 128-bit packed k-mer to a 64-bit hash digest.
[[nodiscard]] __host__ __device__ __forceinline__ uint64_t
packed_kmer_digest64(uint64_t packed_kmer) noexcept {
    return hash64(packed_kmer);
}

[[nodiscard]] __host__ __device__ __forceinline__ uint64_t
packed_kmer_digest64(PackedKmer128 packed_kmer) noexcept {
    return hash64(packed_kmer.lo ^ hash64(packed_kmer.hi));
}

}  // namespace detail

/**
 * @brief Non-owning device reference to sectorized filter storage.
 *
 * Trivially copyable, intended to be passed by value into device code.
 */
template <typename Config>
class filter_ref {
   public:
    using block_type = filter_block<Config>;

    /// Default-constructed empty reference (no shard storage).
    __host__ __device__ constexpr filter_ref() noexcept : blocks_{}, num_blocks_{} {}

    /**
     * @brief Constructs a reference over @p blocks spanning @p num_blocks shards.
     */
    __host__ __device__ constexpr filter_ref(block_type* blocks, uint64_t num_blocks) noexcept
        : blocks_(blocks), num_blocks_(num_blocks) {}

    /// @brief Raw pointer to the first 256-bit filter block (shard array base).
    [[nodiscard]] __host__ __device__ block_type* blocks() const noexcept {
        return blocks_;
    }

    /// @brief Number of 256-bit shards in this filter.
    [[nodiscard]] __host__ __device__ uint64_t num_blocks() const noexcept {
        return num_blocks_;
    }

    /**
     * @brief Maps a minimizer hash to a shard index in @c [0, num_blocks).
     *
     * Uses Lemire's fast-range mapping (@c __umul64hi) so arbitrary non-power-of-two
     * filter capacities are supported without modulo division.
     *
     * @param minimizer_hash Minimizer hash for the k-mer window.
     * @param num_blocks     Number of shards (>= 1).
     */
    [[nodiscard]] __host__ __device__ static uint64_t
    shard_index(uint64_t minimizer_hash, uint64_t num_blocks) noexcept {
        return detail::fast_range(detail::hash64(minimizer_hash), num_blocks);
    }

    /**
     * @brief Directly hashes a packed m-mer to an unmasked shard hash in one 64-bit multiply.
     *
     * Bit-identical to @c detail::hash64(minimizer_hash64(packed_mmer)) because 64-bit
     * multiplication modulo 2^64 is associative: @c (x * K) * K == x * (K * K).
     */
    [[nodiscard]] __host__ __device__ static uint64_t packed_mmer_shard_hash(
        uint64_t packed_mmer
    ) noexcept {
        if constexpr (Config::canonical) {
            packed_mmer = detail::canonical_dna<Config::m>(packed_mmer);
        }
        constexpr uint64_t kMul = 0x9E3779B97F4A7C15ULL;
        constexpr uint64_t kMulSq = kMul * kMul;
        const uint64_t h = packed_mmer * kMulSq;
        return h ^ (h >> 33);
    }

    /// @brief Directly maps an already-canonicalized packed m-mer to its shard index.
    [[nodiscard]] __host__ __device__ static uint64_t
    canonical_mmer_shard_index(uint64_t canonical_mmer, uint64_t num_blocks) noexcept {
        constexpr uint64_t kMul = 0x9E3779B97F4A7C15ULL;
        constexpr uint64_t kMulSq = kMul * kMul;
        const uint64_t h = canonical_mmer * kMulSq;
        return detail::fast_range(h ^ (h >> 33), num_blocks);
    }

    /// @brief Independent secondary primary shard index for two-choice placement.
    [[nodiscard]] __host__ __device__ static uint64_t
    canonical_mmer_alt_shard_index(uint64_t canonical_mmer, uint64_t num_blocks) noexcept {
        return detail::fast_range(
            detail::hash64(canonical_mmer ^ 0x94D049BB133111EBULL), num_blocks
        );
    }

    /**
     * @brief Directly maps a packed m-mer to its shard index in @c [0, num_blocks).
     */
    [[nodiscard]] __host__ __device__ static uint64_t
    packed_mmer_shard_index(uint64_t packed_mmer, uint64_t num_blocks) noexcept {
        return detail::fast_range(packed_mmer_shard_hash(packed_mmer), num_blocks);
    }

    /// @brief Directly maps a packed m-mer to its secondary primary shard index.
    [[nodiscard]] __host__ __device__ static uint64_t
    packed_mmer_alt_shard_index(uint64_t packed_mmer, uint64_t num_blocks) noexcept {
        if constexpr (Config::canonical) {
            packed_mmer = detail::canonical_dna<Config::m>(packed_mmer);
        }
        return canonical_mmer_alt_shard_index(packed_mmer, num_blocks);
    }

    /// @brief Shard index for @p minimizer_hash within this filter.
    [[nodiscard]] __device__ uint64_t shard_index(uint64_t minimizer_hash) const noexcept {
        return shard_index(minimizer_hash, num_blocks_);
    }

    /**
     * @brief Shard a k-mer spills to at @p level of its spill chain.
     *
     * Level 1 is the window of width @ref Config::spillM that the k-mer's smallest anchor
     * selects, which splits the k-mers behind one m-mer but keeps neighbours together.
     * The last level is the k-mer itself.
     *
     * @param packed_kmer   K-mer packed with @ref Config::symbolBits per symbol.
     * @param anchor_offset The k-mer's @ref detail::packed_kmer_anchor_offset.
     * @param level         1 to @ref Config::spillLevels.
     * @param num_blocks    Number of shards (>= 1).
     */
    [[nodiscard]] __device__ static uint64_t spill_shard_index(
        detail::packed_kmer_t<Config> packed_kmer,
        uint32_t anchor_offset,
        uint32_t level,
        uint64_t num_blocks
    ) noexcept {
        if constexpr (Config::canonical) {
            const auto rc = detail::reverse_complement_dna<Config::k>(packed_kmer);
            const bool is_fwd = packed_kmer < rc;
            const auto canon_k = is_fwd ? packed_kmer : rc;
            const uint32_t canon_ao =
                is_fwd ? anchor_offset
                       : (static_cast<uint32_t>(Config::anchorSpan) - 1u - anchor_offset);
            if constexpr (Config::spillLevels == 2) {
                if (level == 1) {
                    const uint32_t off =
                        detail::sampled_window_offset<Config, Config::spillM>(canon_ao);
                    const uint64_t win = detail::canonical_dna<Config::spillM>(
                        detail::extractPackedSubwindow<Config, Config::spillM, Config::k>(
                            canon_k, off
                        )
                    );
                    const uint64_t key = detail::minimizer_hash64(win);
                    return detail::fast_range(
                        detail::hash64(key ^ 0xD6E8FEB86659FD93ULL), num_blocks
                    );
                }
            }
            return detail::fast_range(
                detail::hash64(detail::packed_kmer_digest64(canon_k) ^ 0xA0761D6478BD642FULL),
                num_blocks
            );
        } else {
            if constexpr (Config::spillLevels == 2) {
                if (level == 1) {
                    const uint64_t key = detail::sampled_window_hash<Config, Config::spillM>(
                        packed_kmer, anchor_offset
                    );
                    return detail::fast_range(
                        detail::hash64(key ^ 0xD6E8FEB86659FD93ULL), num_blocks
                    );
                }
            }
            return detail::fast_range(
                detail::hash64(detail::packed_kmer_digest64(packed_kmer) ^ 0xA0761D6478BD642FULL),
                num_blocks
            );
        }
    }

    /**
     * @brief Tests sectorized membership for a packed k-mer against shard words.
     *
     * All findere s-mers must hit set bits in the shard, returns false if any s-mer misses.
     *
     * @param packed_kmer  K-mer packed with @ref Config::symbolBits per symbol.
     * @param shard_words  Four 64-bit words of the target shard (unaligned load path).
     */
    [[nodiscard]] __device__ static bool sectorized_contains_packed_kmer(
        detail::packed_kmer_t<Config> packed_kmer,
        const uint64_t* shard_words
    ) {
        bool present = true;
#if __CUDA_ARCH__ == 900
        _Pragma("unroll 1")
#else
        _Pragma("unroll")
#endif
        for (uint64_t smer_offset = 0; smer_offset < Config::findereSpan; ++smer_offset) {
            if (!present) {
                break;
            }
            const auto smer_key = detail::packed_kmer_smer_key<Config>(packed_kmer, smer_offset);
            if constexpr (Config::wideShards) {
                present = smer_bits_set_shard(smer_key, shard_words);
            } else {
                present = smer_bits_set(smer_key, shard_words);
            }
        }
        return present;
    }

    /**
     * @brief Tests sectorized membership from precomputed findere s-mer keys.
     *
     * @param smer_keys    The @ref Config::findereSpan s-mer keys of one k-mer, in order.
     * @param shard_words  All @ref Config::shardWords words of the target shard.
     */
    template <typename Keys>
    [[nodiscard]] __device__ static bool sectorized_contains_smer_keys(
        const Keys& smer_keys,
        uint32_t base_offset,
        const uint64_t* shard_words
    ) {
        bool present = true;
        _Pragma("unroll")
        for (uint32_t smer_offset = 0; smer_offset < Config::findereSpan; ++smer_offset) {
            if (!present) {
                break;
            }
            if constexpr (Config::wideShards) {
                present = smer_bits_set_shard(smer_keys[base_offset + smer_offset], shard_words);
            } else {
                present = smer_bits_set(smer_keys[base_offset + smer_offset], shard_words);
            }
        }
        return present;
    }

    [[nodiscard]] __device__ static bool sectorized_contains_smer_keys(
        const typename block_type::smer_key* smer_keys,
        const uint64_t* shard_words
    ) {
        return sectorized_contains_smer_keys(smer_keys, 0u, shard_words);
    }

    /**
     * @brief Atomically ORs non-zero per-word Bloom masks into @p block.
     *
     * Used by the insert kernel after warp-local reduction of hash masks.
     */
    __device__ void
    apply_word_masks(block_type& block, uint64_t m0, uint64_t m1, uint64_t m2, uint64_t m3) const {
        if (m0 != 0) {
            detail::atomicOrWord(&block.words[0], m0);
        }
        if (m1 != 0) {
            detail::atomicOrWord(&block.words[1], m1);
        }
        if (m2 != 0) {
            detail::atomicOrWord(&block.words[2], m2);
        }
        if (m3 != 0) {
            detail::atomicOrWord(&block.words[3], m3);
        }
    }

    /**
     * @brief True when every Bloom bit of @p smer_key is set in its filter block of
     * @p shard_words, all @ref Config::shardWords words of a shard.
     *
     * @param first_block Filter block held by the first four words of @p shard_words; the
     *                    other block of a wide shard follows it.
     */
    [[nodiscard]] __device__ __forceinline__ static bool smer_bits_set_shard(
        typename block_type::smer_key smer_key,
        const uint64_t* shard_words,
        uint32_t first_block = 0
    ) {
        if constexpr (Config::wideShards) {
            const bool other = block_type::smerBlock(smer_key) != first_block;
            const uint64_t block_words[4] = {
                other ? shard_words[4] : shard_words[0],
                other ? shard_words[5] : shard_words[1],
                other ? shard_words[6] : shard_words[2],
                other ? shard_words[7] : shard_words[3],
            };
            return smer_bits_set(smer_key, block_words);
        } else {
            return smer_bits_set(smer_key, shard_words);
        }
    }

    /// @brief True when every Bloom bit of @p smer_key is set in the four words
    /// @p shard_words of its filter block.
    [[nodiscard]] __device__ static bool
    smer_bits_set(typename block_type::smer_key smer_key, const uint64_t* shard_words) {
        if constexpr (Config::hashCount == 1) {
            const uint32_t addr = block_type::template sectorizedBitAddress<0>(smer_key);
            const uint64_t w01 = (addr & 64u) ? shard_words[1] : shard_words[0];
            const uint64_t w23 = (addr & 64u) ? shard_words[3] : shard_words[2];
            const uint64_t word = (addr & 128u) ? w23 : w01;
            return (static_cast<uint32_t>(word >> (addr & 63u)) & 1u) != 0;
        } else if constexpr (Config::hashCount == 2) {
            const uint32_t a0 = block_type::template sectorizedBitAddress<0>(smer_key);
            const uint32_t a1 = block_type::template sectorizedBitAddress<1>(smer_key);
            const uint64_t w01 = (a0 & 64u) ? shard_words[1] : shard_words[0];
            const uint64_t w23 = (a1 & 64u) ? shard_words[3] : shard_words[2];
            uint32_t hits =
                static_cast<uint32_t>(w01 >> (a0 & 63u)) & static_cast<uint32_t>(w23 >> (a1 & 63u));
            asm("" : "+r"(hits));
            return (hits & 1u) != 0;
        } else if constexpr (Config::hashCount == 3) {
            const uint32_t a0 = block_type::template sectorizedBitAddress<0>(smer_key);
            const uint32_t a1 = block_type::template sectorizedBitAddress<1>(smer_key);
            const uint32_t a2 = block_type::template sectorizedBitAddress<2>(smer_key);
            const uint64_t w01 = (a0 & 64u) ? shard_words[1] : shard_words[0];
            const uint64_t w23 = (a1 & 64u) ? shard_words[3] : shard_words[2];
            const uint64_t w2_01 = (a2 & 64u) ? shard_words[1] : shard_words[0];
            const uint64_t w2_23 = (a2 & 64u) ? shard_words[3] : shard_words[2];
            const uint64_t w2 = (a2 & 128u) ? w2_23 : w2_01;
            uint32_t hits = static_cast<uint32_t>(w01 >> (a0 & 63u)) &
                            static_cast<uint32_t>(w23 >> (a1 & 63u)) &
                            static_cast<uint32_t>(w2 >> (a2 & 63u));
            asm("" : "+r"(hits));
            return (hits & 1u) != 0;
        } else {
            // Bit 0 of each shifted word is the tested bit.
            uint32_t hits = ~uint32_t{0};
            detail::forEachHashIndex<Config>([&]<uint64_t HashIndex>(
                                                 std::integral_constant<uint64_t, HashIndex>
                                             ) {
                constexpr uint64_t s = HashIndex % Config::blockWordCount;
                hits &= static_cast<uint32_t>(
                    shard_words[s] >> block_type::template sectorizedBitAddress<HashIndex>(smer_key)
                );
            });
            // Otherwise the compiler splits the test into one 64-bit compare per address.
            asm("" : "+r"(hits));
            return (hits & 1u) != 0;
        }
    }

   private:
    block_type* blocks_{};
    uint64_t num_blocks_{};
};

}  // namespace cusbf
