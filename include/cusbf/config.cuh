#pragma once

#include <cuda/std/bit>
#include <cuda/version>

#include <cusbf/Alphabet.cuh>

// cuSBF builds against the CCCL commit pinned in subprojects/cccl.wrap, not the toolkit's copy.
static_assert(
    CCCL_VERSION == 3007000,
    "cuSBF requires its vendored CCCL 3.7.0, put the cccl subproject's include directories first"
);

namespace cusbf {

namespace detail {

/**
 * @brief Width of the anchor that picks the @p width -mer of a k-mer (mod-minimizer sampling).
 *
 * The sampled window starts at the offset of the k-mer's smallest anchor, modulo the
 * number of windows in the k-mer. A short anchor moves less often than the smallest
 * window does, so consecutive k-mers share their window, and with it their shard, for
 * longer. When @p width is too short for that, the anchor is the window itself: the
 * plain minimizer.
 *
 * @param base Shortest anchor, long enough that its values rarely repeat within a k-mer.
 */
[[nodiscard]] constexpr uint64_t
mod_anchor_width(uint64_t k, uint64_t width, uint64_t base, bool canonical = false) {
    if (width < base) {
        return width;
    }
    const uint64_t span = k - width + 1;
    // In non-canonical mode, when width - base < span the strict modular formula would
    // degrade to a plain minimizer (anchorWidth == width); keeping anchorWidth == base
    // yields at most one wrap (k - base + 1 < 2 * span) with longer minimizer runs.
    // Canonical mode requires (k - anchorWidth + 1) % span == 0 for strand-invariant wrapping.
    if (!canonical && (width - base) < span) {
        return base;
    }
    return base + (width - base) % span;
}

}  // namespace detail

/**
 * @brief Recommended Bloom hash count (@c 1, @c 2, or @c 4) for a target bits/k-mer budget.
 *
 * With findere active (@c k - s >= 3), consecutive k-mers share overlapping s-mers across
 * each minimizer run, so fewer hashes per s-mer keep shards near ~26% fill without hitting
 * the spill threshold. Falls back to @c 4 when findere is off or narrow (@c k - s < 3).
 */
template <Alphabet Alphabet_ = DnaAlphabet>
[[nodiscard]] constexpr uint64_t
recommended_hash_count(uint16_t k, uint16_t s, uint16_t m, double target_bits_per_kmer) {
    if (s >= k || static_cast<uint64_t>(k - s) < 3) {
        return 4;
    }
    const uint64_t symbol_bits = cuda::std::bit_width(Alphabet_::symbolCount - 1);
    const uint64_t anchor_base = (7 + symbol_bits) / symbol_bits;
    const uint64_t anchor_width = detail::mod_anchor_width(k, m, anchor_base);
    const uint64_t min_span = k - m + 1;
    const uint64_t anchor_span = k - anchor_width + 1;
    const uint64_t wraps = (anchor_span - 1) / min_span;
    const double avg_run = static_cast<double>(anchor_span + 1) / static_cast<double>(2 + wraps);
    const double smers_per_kmer = 1.0 + static_cast<double>(k - s) / avg_run;
    const double ideal_h = 0.30 * target_bits_per_kmer / smers_per_kmer;
    if (ideal_h < 1.4) {
        return 1;
    }
    if (ideal_h < 2.4) {
        return 2;
    }
    if (ideal_h < 3.4) {
        return 3;
    }
    return 4;
}

/**
 * @brief Recommended per-shard spill threshold (@c shardCapBits) for a target bits/k-mer budget.
 *
 * Because findere shard FPR scales as @c (b/256)^(H*(k-s+1)), a small tail of over-loaded
 * shards dominates false positives at >= 10 bpk. Lowering the cap when mean shard fill is
 * low clips that tail into empty spill shards with minimal query overhead.
 *
 * @param shard_bits Bits per shard, @ref Config::shardBits (512 with wide shards).
 */
[[nodiscard]] constexpr uint32_t recommended_shard_cap_bits(
    uint64_t hash_count,
    double target_bits_per_kmer,
    uint64_t shard_bits = 256
) {
    const auto scale = static_cast<uint32_t>(shard_bits / 256);
    if (target_bits_per_kmer < 8.5 || hash_count <= 1) {
        return 144u * scale;
    }
    if (target_bits_per_kmer < 16.0) {
        return ((hash_count >= 2) ? 120u : 144u) * scale;
    }
    return 128u * scale;
}

namespace detail {

template <Alphabet Alphabet_>
[[nodiscard]] constexpr uint16_t default_spill_m(uint16_t k, uint16_t m) {
    if (m >= k) {
        return 0;
    }
    const uint64_t sym_bits = cuda::std::bit_width(Alphabet_::symbolCount - 1);
    const uint16_t max_u64_m = static_cast<uint16_t>(64 / sym_bits);
    const uint16_t mid = static_cast<uint16_t>((k + m + 1) / 2);
    const uint16_t capped = mid < max_u64_m ? mid : max_u64_m;
    return capped > m ? capped : 0;
}

}  // namespace detail

/// @brief GPU Super Bloom filter (defined in @ref filter.cuh).
template <typename Config>
class filter;

/**
 * @brief Compile-time configuration for a cusbf::filter.
 *
 * All filter behaviour (k-mer length, minimizer width, s-mer width, hash
 * count, CUDA block size, and alphabet) is encoded in this struct so that
 * separate configurations produce completely independent Filter types with
 * zero run-time overhead.
 *
 * @tparam K_             k-mer length (k * symbolBits <= 128: up to 64 DNA, 25 protein).
 * @tparam S_             s-mer width used as the Bloom hash seed (1-k, s * symbolBits <= 128).
 * @tparam M_             width of the m-mer that selects a k-mer's shard (1-k).
 * @tparam HashCount_     number of independent Bloom hash functions (1, 2, 4, 8, 12, or 16;
 *                        defaults to 2 when findere is active with @c K_ - S_ >= 3, else 4).
 *                        Use @ref recommended_hash_count to tune for a target bits/k-mer budget.
 * @tparam CudaBlockSize_ CUDA threads per block (multiple of 32, default 256).
 * @tparam Alphabet_      byte-to-symbol alphabet encoding.
 * @tparam SpillM_        minimizer width that spreads the k-mers of a full shard (m < SpillM_ <= k,
 *                        default halfway between m and k), 0 turns spilling off.
 * @tparam Canonical_     strand-invariant canonical DNA mode (default false).
 * @tparam TwoChoice_     BlowChoc cost-aware two-choice primary shard placement (default false);
 *                        reduces shard load variance and FPR ~3-6x at the cost of checking a
 *                        second primary shard on misses.
 * @tparam WideShards_    512-bit shards made of two 256-bit blocks (default false). Each s-mer
 *                        keeps its bits in the block its hash picks, which evens out shard
 *                        load and lowers FPR at the cost of a second 32-byte sector per
 *                        inserted or found run. Combines with @p TwoChoice_.
 */
template <
    uint16_t K_,
    uint16_t S_,
    uint16_t M_,
    uint64_t HashCount_ = (K_ >= S_ && K_ - S_ >= 3) ? 2 : 4,
    uint64_t CudaBlockSize_ = 256,
    Alphabet Alphabet_ = DnaAlphabet,
    uint16_t SpillM_ = detail::default_spill_m<Alphabet_>(K_, M_),
    bool Canonical_ = false,
    bool TwoChoice_ = false,
    bool WideShards_ = false>
struct Config {
    using Alphabet = Alphabet_;

    /// K-mer length in symbols.
    static constexpr uint16_t k = K_;
    /// Minimizer width in symbols.
    static constexpr uint16_t m = M_;
    /// S-mer width (Bloom hash seed) in symbols.
    static constexpr uint16_t s = S_;
    /// Independent Bloom hash functions.
    static constexpr uint64_t hashCount = HashCount_;
    /// Strand-invariant canonical DNA mode (indexes @c min(kmer, rc(kmer))).
    static constexpr bool canonical = Canonical_;
    /// Cost-aware two-choice primary shard placement (BlowChoc power-of-two choices).
    static constexpr bool twoChoice = TwoChoice_;
    /// 512-bit shards: two 256-bit blocks, each s-mer in the block its hash picks.
    static constexpr bool wideShards = WideShards_;
    /// Number of symbols in the alphabet.
    static constexpr uint64_t alphabetSize = Alphabet::symbolCount;
    /// Input bytes per symbol.
    static constexpr uint64_t symbolWidth = Alphabet::symbolWidth;
    /// Bits per packed symbol in a uint64_t k-mer.
    static constexpr uint64_t symbolBits = cuda::std::bit_width(alphabetSize - 1);
    /// Low @ref symbolBits mask for one encoded symbol.
    static constexpr uint64_t symbolMask = (uint64_t{1} << symbolBits) - 1;
    /// Bits per filter block, the unit that holds all bits of one s-mer.
    static constexpr uint64_t filterBlockBits = 256;
    /// Filter blocks per shard.
    static constexpr uint64_t shardBlocks = wideShards ? 2 : 1;
    /// Bits per shard, the unit a minimizer selects.
    static constexpr uint64_t shardBits = filterBlockBits * shardBlocks;
    /// CUDA threads per kernel block.
    static constexpr uint64_t cudaBlockSize = CudaBlockSize_;

    /// Bits per shard word.
    static constexpr uint64_t wordBits = 64;
    /// 64-bit words per 256-bit filter block.
    static constexpr uint64_t blockWordCount = filterBlockBits / wordBits;
    /// 64-bit words per shard.
    static constexpr uint64_t shardWords = blockWordCount * shardBlocks;
    /// M-mers per k-mer window.
    static constexpr uint64_t minimizerSpan = k - m + 1;
    /// Shortest anchor of @ref detail::mod_anchor_width.
    static constexpr uint64_t anchorBase = (7 + symbolBits) / symbolBits;
    /// Width of the anchor that picks a k-mer's m-mer.
    static constexpr uint64_t anchorWidth = detail::mod_anchor_width(k, m, anchorBase, canonical);
    /// Anchors per k-mer window.
    static constexpr uint64_t anchorSpan = k - anchorWidth + 1;
    /// S-mers hashed per k-mer (findere).
    static constexpr uint64_t findereSpan = k - s + 1;
    /// Threads cooperating on insert.
    static constexpr uint64_t insertGroupSize = blockWordCount;
    /// Threads cooperating on query (fused path).
    static constexpr uint64_t queryGroupSize = 1;
    /// Max consecutive k-mers per warp run.
    static constexpr uint64_t maxRunKmers = cudaBlockSize;

    /**
     * Minimizer width of the first spill level, 0 when spilling is off.
     *
     * A repeat puts far more k-mers behind one m-mer than a shard can hold. Once a
     * shard holds @ref shardCapBits bits it is full: k-mers it does not already contain go
     * to a shard chosen by their sampled spillM-mer and, if that one is full too, to a shard
     * chosen by the whole k-mer. Queries follow the same chain, so a filter sized below
     * about 8 bits per k-mer, where most shards fill up, should turn spilling off.
     */
    static constexpr uint16_t spillM = SpillM_;
    /// Shards a k-mer can spill to after its minimizer shard.
    static constexpr uint32_t spillLevels = spillM == 0 ? 0 : (spillM < k ? 2 : 1);
    /// Set bits from which a shard is full and takes no k-mers it does not contain.
    static constexpr uint64_t shardCapBits = shardBits * 9 / 16;
    /// @ref shardWords times the set bits any word of a shard may hold, however inserts race.
    static constexpr uint64_t shardCeilingBits = shardBits * 11 / 16;

    static_assert(k > 0, "k must be positive");
    static_assert(symbolWidth > 0, "alphabet symbolWidth must be positive");
    static_assert(m > 0 && m <= k, "m must satisfy 0 < m <= k");
    static_assert(s > 0 && s <= k, "s must satisfy 0 < s <= k");
    static_assert(
        spillM == 0 || (spillM > m && spillM <= k),
        "SpillM_ must be 0 or satisfy m < SpillM_ <= k"
    );
    static_assert(k * symbolBits <= 128, "k-mer must fit in 128 bits");
    static_assert(m * symbolBits <= 64, "m-mer must fit in one packed uint64_t");
    static_assert(s * symbolBits <= 128, "s-mer must fit in 128 bits");
    static_assert(spillM * symbolBits <= 64, "spillM-mer must fit in one packed uint64_t");
    static_assert(
        !canonical || std::same_as<Alphabet, DnaAlphabet>,
        "Canonical mode is only supported for DnaAlphabet"
    );
    static_assert(anchorSpan <= 96, "Anchor span exceeds block rank table limit");
    static_assert(findereSpan <= 65, "Findere span exceeds warp tail limit");
    static_assert(hashCount > 0, "At least one Bloom hash is required");
    static_assert(hashCount <= 16, "This implementation provides 16 multiplicative salts");
    static_assert(filterBlockBits >= wordBits, "Filter block must contain at least one word");
    static_assert(
        cuda::std::has_single_bit(filterBlockBits),
        "Filter block size must be a power of two"
    );
    static_assert(filterBlockBits % wordBits == 0, "Filter block size must align to the word size");
    static_assert(blockWordCount <= 32, "At most one warp may cooperate on a filter block");
    static_assert(
        cuda::std::has_single_bit(blockWordCount),
        "blockWordCount must be a power of two"
    );
    static_assert(insertGroupSize <= 32, "insertGroupSize must fit in one warp");
    static_assert(queryGroupSize <= 32, "queryGroupSize must fit in one warp");
    static_assert(
        cuda::std::has_single_bit(insertGroupSize),
        "insertGroupSize must be a power of two"
    );
    static_assert(
        cuda::std::has_single_bit(queryGroupSize),
        "queryGroupSize must be a power of two"
    );
    static_assert(
        hashCount == 3 || hashCount % blockWordCount == 0 || blockWordCount % hashCount == 0,
        "Hash count must be 3, divide, or be a multiple of blockWordCount"
    );
    static_assert(cudaBlockSize % 32 == 0, "CUDA block size must be a multiple of one warp");
    static_assert(
        cudaBlockSize % insertGroupSize == 0,
        "cudaBlockSize must divide insertGroupSize"
    );
    static_assert(cudaBlockSize % queryGroupSize == 0, "cudaBlockSize must divide queryGroupSize");
};

/// @brief Convenience alias for strand-invariant canonical DNA configurations.
template <
    uint16_t K_,
    uint16_t S_,
    uint16_t M_,
    uint64_t HashCount_ = (K_ >= S_ && K_ - S_ >= 3) ? 2 : 4,
    uint64_t CudaBlockSize_ = 256,
    uint16_t SpillM_ = detail::default_spill_m<DnaAlphabet>(K_, M_),
    bool TwoChoice_ = false,
    bool WideShards_ = false>
using CanonicalConfig = Config<
    K_,
    S_,
    M_,
    HashCount_,
    CudaBlockSize_,
    DnaAlphabet,
    SpillM_,
    true,
    TwoChoice_,
    WideShards_>;

}  // namespace cusbf
