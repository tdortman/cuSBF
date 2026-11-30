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

/// @brief Low rank bits that hold an anchor's position among the k-mers of a block.
inline constexpr uint32_t kAnchorPositionMask = 2047;

/**
 * @brief Rank of an anchor among the anchors of consecutive k-mers.
 *
 * The position fills the low bits, so minimizing selects the leftmost smallest anchor
 * (pass @c kAnchorPositionMask - position to break ties rightmost for canonical mode).
 * For standard 4-base DNA anchors:
 *  - non-canonical: prefers C-Lyndon 4-mers (@c C[ATG][ATG][ATG], 27/256) in the top bit
 *  - canonical: ranks @c min(a, rc(a)) and prefers symmetric @c AT-GC-AT 4-mers
 */
template <typename Config>
[[nodiscard]] __device__ __forceinline__ uint32_t anchor_rank_key(uint64_t packed_anchor) {
    uint64_t key = packed_anchor;
    if constexpr (Config::canonical) {
        key = canonical_dna<Config::anchorWidth>(packed_anchor);
    }
    const uint32_t folded = static_cast<uint32_t>(key) ^ static_cast<uint32_t>(key >> 32);
    const uint32_t h = (folded ^ 0x85EBCA6Bu) * 0x9E3779B1u;
    if constexpr (
        std::same_as<typename Config::Alphabet, DnaAlphabet> && Config::anchorWidth == 4 &&
        Config::canonical
    ) {
        // Symmetric AT-GC-AT tiering: even bits of folded are 1 iff C/G (invariant under rc).
        // XOR 0x14 flips the middle two bases so [AT][CG][CG][AT] maps to tier 0, preserving
        // lexicographic order over (b0, !b1, !b2, b3) in 2 ops instead of per-bit extraction.
        const uint32_t sym = (folded ^ 0x14u) & 0x55u;
        return (sym << 25) | ((h >> 2) & 0x01FFF800u);
    } else if constexpr (
        std::same_as<typename Config::Alphabet, DnaAlphabet> && !Config::canonical &&
        Config::anchorWidth >= 4 && Config::anchorWidth <= 8
    ) {
        // DnaAlphabet: A=0(00), C=1(01), T=2(10), G=3(11). XOR 0x55.. maps C -> 00;
        // not_c == want iff base 0 is C and bases 1..(r-1) are non-C (zero overlap at
        // period 1..r-1).
        constexpr uint32_t mask55 =
            0x55555555u >> (32u - 2u * static_cast<uint32_t>(Config::anchorWidth));
        constexpr uint32_t want = mask55 >> 2;
        const uint32_t xc = folded ^ mask55;
        const uint32_t not_c = (xc | (xc >> 1)) & mask55;
        const uint32_t tier = (not_c != want) ? 0x80000000u : 0u;
        return tier | (h & 0x7FFFF800u);
    } else {
        return h & ~kAnchorPositionMask;
    }
}

template <typename Config>
[[nodiscard]] __device__ __forceinline__ uint32_t
anchor_rank(uint64_t packed_anchor, uint32_t position) {
    return anchor_rank_key<Config>(packed_anchor) | position;
}

/// @brief Offset of the @p Width -mer selected by @p anchor_offset (fast branchless modulo).
template <typename Config, uint64_t Width>
[[nodiscard]] __device__ __forceinline__ uint32_t sampled_window_offset(uint32_t anchor_offset) {
    constexpr uint32_t span = static_cast<uint32_t>(Config::k - Width + 1);
    if constexpr (Config::anchorSpan <= span) {
        return anchor_offset;
    } else if constexpr (Config::anchorSpan <= 2u * span) {
        return (anchor_offset >= span) ? (anchor_offset - span) : anchor_offset;
    } else {
        return anchor_offset % span;
    }
}

/// @brief Hash of the @p Width -mer that the anchor at @p anchor_offset of a packed k-mer selects.
template <typename Config, uint64_t Width>
[[nodiscard]] __device__ __forceinline__ uint64_t
sampled_window_hash(packed_kmer_t<Config> packed_kmer, uint32_t anchor_offset) {
    const uint32_t offset = sampled_window_offset<Config, Width>(anchor_offset);
    uint64_t packed_window = extractPackedSubwindow<Config, Width, Config::k>(packed_kmer, offset);
    if constexpr (Config::canonical) {
        packed_window = canonical_dna<Width>(packed_window);
    }
    return minimizer_hash64(packed_window);
}

/// @brief Offset of the smallest anchor of a packed k-mer (canonical-aware).
template <typename Config>
[[nodiscard]] __device__ __forceinline__ uint32_t
packed_kmer_anchor_offset(packed_kmer_t<Config> packed_kmer) {
    if constexpr (Config::canonical) {
        const bool is_fwd = packed_kmer < reverse_complement_dna<Config::k>(packed_kmer);
        uint32_t smallest = ~uint32_t{0};
        _Pragma("unroll")
        for (uint32_t p = 0; p < Config::anchorSpan; ++p) {
            const uint32_t key = anchor_rank_key<Config>(
                extractPackedSubwindow<Config, Config::anchorWidth, Config::k>(packed_kmer, p)
            );
            const uint32_t tie = is_fwd ? p : (kAnchorPositionMask - p);
            smallest = min(smallest, key | tie);
        }
        const uint32_t raw = smallest & kAnchorPositionMask;
        return is_fwd ? raw : (kAnchorPositionMask - raw);
    } else {
        uint32_t smallest = ~uint32_t{0};
        _Pragma("unroll")
        for (uint32_t p = 0; p < Config::anchorSpan; ++p) {
            smallest = min(
                smallest,
                anchor_rank<Config>(
                    extractPackedSubwindow<Config, Config::anchorWidth, Config::k>(packed_kmer, p),
                    p
                )
            );
        }
        return smallest & kAnchorPositionMask;
    }
}

/// @brief Hashes a packed 64-bit s-mer with high-half folding before multiplicative mixing.
[[nodiscard]] __host__ __device__ __forceinline__ uint64_t
smer_hash64(uint64_t packed_smer) noexcept {
    return hash64(packed_smer ^ (packed_smer >> 32));
}

/// @brief Hashes a packed 128-bit s-mer so every bit of both halves affects all hash bits.
[[nodiscard]] __host__ __device__ __forceinline__ uint64_t
smer_hash64(PackedKmer128 packed_smer) noexcept {
    const uint64_t mixed = packed_smer.lo ^ hash64(packed_smer.hi ^ 0x94D049BB133111EBULL);
    return hash64(mixed ^ (mixed >> 32));
}

/// @brief Extracts canonical subwindow of width @c W at @p off using precomputed @p rc_kmer.
template <typename Config, uint64_t W>
[[nodiscard]] __device__ __forceinline__ packed_window_t<Config, W>
extract_canonical_subwindow_from_rc(
    packed_kmer_t<Config> kmer,
    packed_kmer_t<Config> rc_kmer,
    uint32_t off
) noexcept {
    const auto fwd = extractPackedSubwindow<Config, W, Config::k>(kmer, off);
    if constexpr (Config::canonical) {
        if constexpr (std::same_as<packed_kmer_t<Config>, uint64_t>) {
            const uint64_t rev =
                (rc_kmer >> (off * Config::symbolBits)) & packedWindowMask<Config, W>();
            return fwd < rev ? fwd : rev;
        } else {
            return canonical_dna<W>(fwd);
        }
    } else {
        return fwd;
    }
}

/// @brief Bloom hash for the s-mer at @p start within a packed k-mer, reusing @p rc_kmer.
template <typename Config>
[[nodiscard]] __device__ __forceinline__ uint64_t packed_kmer_smer_hash_from_rc(
    packed_kmer_t<Config> packed_kmer,
    packed_kmer_t<Config> rc_kmer,
    uint32_t start
) {
    return smer_hash64(
        extract_canonical_subwindow_from_rc<Config, Config::s>(packed_kmer, rc_kmer, start)
    );
}

/**
 * @brief Bloom hash for the s-mer at @p start within a packed k-mer.
 *
 * A product bit depends only on key bits at or below it. Folding the high half of the
 * s-mer onto the low half first makes every top bit of the hash depend on every symbol,
 * so two s-mers that differ in one symbol share no bit address by construction.
 */
template <typename Config>
[[nodiscard]] __device__ __forceinline__ uint64_t
packed_kmer_smer_hash(packed_kmer_t<Config> packed_kmer, uint64_t start) {
    packed_smer_t<Config> packed_smer =
        extractPackedSubwindow<Config, Config::s, Config::k>(packed_kmer, start);
    if constexpr (Config::canonical) {
        packed_smer = canonical_dna<Config::s>(packed_smer);
    }
    return smer_hash64(packed_smer);
}

/// @brief Key of the s-mer at @p start within a packed k-mer (@ref filter_block::smerKey).
template <typename Config>
[[nodiscard]] __device__ __forceinline__ typename filter_block<Config>::smer_key
packed_kmer_smer_key(packed_kmer_t<Config> packed_kmer, uint64_t start) {
    auto key = filter_block<Config>::smerKey(packed_kmer_smer_hash<Config>(packed_kmer, start));
    // The compiler otherwise rebuilds a packed key from the hash at every test of it.
    if constexpr (sizeof(key) == 4) {
        asm("" : "+r"(key));
    }
    return key;
}

/// @brief Loads the four 64-bit words of filter block @p block of a shard with 256-bit
/// (sm_100+) or 128-bit vector loads.
template <typename Config>
__device__ __forceinline__ void load_shard_words4(
    const filter_block<Config>* shards,
    uint64_t shard_index,
    uint64_t* w,
    uint32_t block = 0
) {
    const uint64_t* words = shards[shard_index].words + Config::blockWordCount * block;
#if __CUDA_ARCH__ >= 1000
    load256BitGlobalNC(words, w[0], w[1], w[2], w[3]);
#else
    load128BitGlobalNC(words + 0, w[0], w[1]);
    load128BitGlobalNC(words + 2, w[2], w[3]);
#endif
}

/// @brief Coherently loads four 64-bit words of a mutable shard (for inserts).
__device__ __forceinline__ void load_shard_words4_coherent(const uint64_t* words, uint64_t* w) {
#if __CUDA_ARCH__ >= 1000
    load256BitGlobal(words, w[0], w[1], w[2], w[3]);
#else
    load128BitGlobal(words + 0, w[0], w[1]);
    load128BitGlobal(words + 2, w[2], w[3]);
#endif
}

/// @brief Coherently loads all @ref Config::shardWords words of a mutable shard.
template <typename Config>
__device__ __forceinline__ void load_shard_words_coherent(const uint64_t* words, uint64_t* w) {
    _Pragma("unroll")
    for (uint32_t block = 0; block < Config::shardBlocks; ++block) {
        load_shard_words4_coherent(
            words + Config::blockWordCount * block, w + Config::blockWordCount * block
        );
    }
}

/// @brief True when a byte-sequence kernel uses the 8-base packed DNA cell tile.
template <typename Config>
inline constexpr bool kUsePackedDnaCellTile =
    std::same_as<typename Config::Alphabet, DnaAlphabet> && Config::k <= 32;

/// @brief Number of 32-bit packed DNA cells needed for @p kmers k-mers (with 4-cell halo).
template <typename Config>
[[nodiscard]] constexpr uint64_t packed_dna_tile_cells(uint64_t kmers) {
    return (kmers + Config::k - 1 + 7) / 8 + 4;
}

/// @brief Packs @c K encoded symbols from a packed 8-base DNA cell tile starting at @p start.
template <typename Config, uint64_t K>
__device__ __forceinline__ uint64_t pack_kmer_from_tile(const uint32_t* cells, uint64_t start) {
    static_assert(K >= 1 && K <= 32, "Packed DNA cell tile requires 1 <= K <= 32");
    const uint64_t cell = start >> 3;
    const uint32_t rem = static_cast<uint32_t>(start & 7u);
    if constexpr (K <= 8) {
        const uint32_t pair = ((cells[cell] & 0xFFFFu) << 16) | (cells[cell + 1] & 0xFFFFu);
        return static_cast<uint64_t>(
            (pair >> (32u - 2u * rem - 2u * static_cast<uint32_t>(K))) &
            ((uint32_t{1} << (2u * static_cast<uint32_t>(K))) - 1u)
        );
    } else if constexpr (K <= 24) {
        uint64_t high = (static_cast<uint64_t>(cells[cell] & 0xFFFFu) << 48) |
                        (static_cast<uint64_t>(cells[cell + 1] & 0xFFFFu) << 32) |
                        (static_cast<uint64_t>(cells[cell + 2] & 0xFFFFu) << 16) |
                        static_cast<uint64_t>(cells[cell + 3] & 0xFFFFu);
        high <<= 2u * rem;
        return high >> (64u - 2u * K);
    } else {
        uint64_t high = (static_cast<uint64_t>(cells[cell] & 0xFFFFu) << 48) |
                        (static_cast<uint64_t>(cells[cell + 1] & 0xFFFFu) << 32) |
                        (static_cast<uint64_t>(cells[cell + 2] & 0xFFFFu) << 16) |
                        static_cast<uint64_t>(cells[cell + 3] & 0xFFFFu);
        if (rem != 0u) {
            const uint32_t shift = 2u * rem;
            const uint64_t low = static_cast<uint64_t>(cells[cell + 4] & 0xFFFFu) << 48;
            high = (high << shift) | (low >> (64u - shift));
        }
        return high >> (64u - 2u * K);
    }
}

/// @brief Packs @c Count consecutive k-mers from a packed 8-base DNA cell tile.
template <typename Config, uint32_t Count>
__device__ __forceinline__ void
pack_consecutive_kmers_from_tile(const uint32_t* cells, uint64_t start, uint64_t* kmers) {
    static_assert(Config::k >= 1 && Config::k <= 32, "Packed DNA cell tile requires 1 <= k <= 32");
    static_assert(
        Count >= 1 && Count <= 8, "Packed DNA cell tile supports 1..8 consecutive k-mers"
    );
    const uint64_t cell = start >> 3;
    const uint32_t rem = static_cast<uint32_t>(start & 7u);
    uint64_t high = (static_cast<uint64_t>(cells[cell] & 0xFFFFu) << 48) |
                    (static_cast<uint64_t>(cells[cell + 1] & 0xFFFFu) << 32) |
                    (static_cast<uint64_t>(cells[cell + 2] & 0xFFFFu) << 16) |
                    static_cast<uint64_t>(cells[cell + 3] & 0xFFFFu);
    uint64_t low = static_cast<uint64_t>(cells[cell + 4] & 0xFFFFu) << 48;
    if (rem != 0u) {
        const uint32_t shift = 2u * rem;
        high = (high << shift) | (low >> (64u - shift));
        low <<= shift;
    }
    constexpr uint32_t rshift = static_cast<uint32_t>(64u - 2u * Config::k);
    _Pragma("unroll")
    for (uint32_t i = 0; i < Count; ++i) {
        kmers[i] = high >> rshift;
        if constexpr (Count > 1) {
            if (i + 1 < Count) {
                high = (high << 2) | (low >> 62);
                low <<= 2;
            }
        }
    }
}

/// @brief Packs @c K encoded symbols from a shared-memory tile starting at @p start.
template <typename Config, uint64_t K>
__device__ __forceinline__
    cuda::std::conditional_t<(K * Config::symbolBits <= 64), uint64_t, PackedKmer128>
    pack_kmer_from_tile(const uint8_t* tile, uint64_t start) {
    if constexpr (K * Config::symbolBits <= 64) {
        uint64_t packed = 0;
        _Pragma("unroll")
        for (uint64_t i = 0; i < K; ++i) {
            packed = (packed << Config::symbolBits) | (tile[start + i] & Config::symbolMask);
        }
        return packed;
    } else {
        PackedKmer128 packed{0, 0};
        _Pragma("unroll")
        for (uint64_t i = 0; i < K; ++i) {
            packed = packed.shl(static_cast<uint32_t>(Config::symbolBits));
            packed.lo |= (tile[start + i] & Config::symbolMask);
        }
        return packed;
    }
}

/// @brief Slides a 64-bit packed k-mer window by one encoded base.
template <typename Config, uint64_t K>
__device__ __forceinline__ uint64_t advance_packed_kmer(uint64_t packed, uint8_t new_base) {
    return ((packed << Config::symbolBits) | (new_base & Config::symbolMask)) &
           packedWindowMask<Config, K>();
}

/// @brief Slides a 128-bit packed k-mer window by one encoded base.
template <typename Config, uint64_t K>
__device__ __forceinline__ PackedKmer128
advance_packed_kmer(PackedKmer128 packed, uint8_t new_base) {
    packed = packed.shl(static_cast<uint32_t>(Config::symbolBits));
    packed.lo |= (new_base & Config::symbolMask);
    return mask_packed_kmer128<static_cast<uint32_t>(K * Config::symbolBits)>(packed);
}

/**
 * @brief Bytes of a symbol tile for @p kmers k-mers.
 *
 * @ref pack_consecutive_kmers_from_tile reads whole words, up to 36 bytes from the word
 * that holds its start.
 */
template <typename Config>
[[nodiscard]] constexpr uint64_t symbol_tile_bytes(uint64_t kmers) {
    return kmers + 4 * ((Config::k + 7) / 4);
}

/**
 * @brief Packs the @p Count consecutive k-mers starting at tile offset @p start.
 *
 * @p tile must be four-byte aligned and hold @ref symbol_tile_bytes.
 */
template <typename Config, uint32_t Count>
__device__ __forceinline__ void pack_consecutive_kmers_from_tile(
    const uint8_t* tile,
    uint64_t start,
    packed_kmer_t<Config>* kmers
) {
    constexpr bool word_pack =
        (Config::k * Config::symbolBits <= 64) && Config::symbolBits == 2 && Config::k < 32;
    if constexpr (word_pack) {
        // A word holds four symbols, the first in its low byte. The product gathers
        // their low two bits into its top byte, the first symbol highest.
        const auto group = [](uint32_t word) {
            return ((word & 0x03030303u) * 0x40100401u) >> 24;
        };
        const auto skip = static_cast<uint32_t>(2 * (start & 3));
        const auto* tile_words = reinterpret_cast<const uint32_t*>(tile + (start & ~uint64_t{3}));
        uint64_t symbols = 0;
        _Pragma("unroll")
        for (uint32_t i = 0; i < 8; ++i) {
            symbols = (symbols << 8) | group(tile_words[i]);
        }
        // An unaligned start takes the rest of its 32 symbols from the next word.
        if (skip != 0) {
            symbols = (symbols << skip) | (group(tile_words[8]) >> (8 - skip));
        }
        kmers[0] = symbols >> (2 * (32 - Config::k));
        if constexpr (Count > 1) {
            kmers[1] = (symbols >> (2 * (31 - Config::k))) & packedWindowMask<Config, Config::k>();
        }
    } else {
        kmers[0] = pack_kmer_from_tile<Config, Config::k>(tile, start);
    }
    _Pragma("unroll")
    for (uint32_t i = word_pack ? 2 : 1; i < Count; ++i) {
        kmers[i] =
            advance_packed_kmer<Config, Config::k>(kmers[i - 1], tile[start + i + Config::k - 1]);
    }
}

/**
 * @brief Ranks of the anchors of a block's k-mers, by block position.
 *
 * When @c Count == 4 and @c anchorSpan is a multiple of 4 in [8, 96] (including standard
 * k=31, m=18 with anchorSpan=28), stores per-thread 4-anchor group minimums alongside the
 * three leading anchors in a stride-1 bank-conflict-free SoA layout (@c data[4][numSlots]).
 * This cuts Stage-2 @c VIMNMX instructions nearly in half (34 -> 18) and shared-memory loads
 * by 4x while using less shared memory than the flat vector layout.
 */
template <typename Config, uint32_t Count>
struct BlockAnchorRanks {
    static constexpr uint32_t threadRanks = (Config::anchorSpan + Count + 2) / 4 * 4;
    static constexpr bool useGroupMin = (Count == 4) && (Config::anchorSpan >= 8) &&
                                        (Config::anchorSpan % 4 == 0) && (Config::anchorSpan <= 96);
    static constexpr uint32_t numGroups = useGroupMin ? (Config::anchorSpan / 4) : 0;
    static constexpr uint32_t numSlots = Config::cudaBlockSize + (useGroupMin ? numGroups : 0);

    union Storage {
        uint4 vectors[useGroupMin ? 1u : (Config::cudaBlockSize + threadRanks / 4 - 1)];
        // data[0..2]: prefix-mins of anchors 0..2 of slot t; data[3]: min of all 4 anchors.
        uint32_t data[4][useGroupMin ? numSlots : 1u];
    };
    struct EmptyStorage {};

    Storage left;
    [[no_unique_address]] cuda::std::conditional_t<Config::canonical, Storage, EmptyStorage> right;
};

/// @brief Elementwise min: single-cycle 2x16-bit SIMD @c __vminu2 when Packed2x16 is true.
template <bool Packed2x16>
[[nodiscard]] __device__ __forceinline__ uint32_t anchor_min(uint32_t a, uint32_t b) {
    if constexpr (Packed2x16) {
        return __vminu2(a, b);
    } else {
        return min(a, b);
    }
}

/// @brief Warp-local log-depth shuffle reduction of 4-anchor groups (zero smem, zero block sync).
template <typename Config, uint32_t Count, bool Packed2x16 = false>
__device__ __forceinline__ void warp_reduce_anchor_pass(
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t ha0,
    uint32_t ha1,
    uint32_t ha2,
    uint32_t ha3,
    uint32_t* smallest
) {
    constexpr uint32_t full_warp = 0xFFFFFFFFu;
    constexpr uint32_t span = Config::anchorSpan;
    constexpr uint32_t full_groups = span / 4u;
    constexpr uint32_t rem = span & 3u;
    constexpr uint32_t mid = full_groups - 1u;
    const uint32_t lane = threadIdx.x & 31u;

    auto amin = [](uint32_t x, uint32_t y) -> uint32_t {
        return anchor_min<Packed2x16>(x, y);
    };

    auto shfl_pair = [&](uint32_t val, uint32_t halo, uint32_t delta) -> uint32_t {
        const uint32_t from_warp = __shfl_down_sync(full_warp, val, delta);
        const uint32_t from_halo = __shfl_sync(full_warp, halo, (lane + delta) & 31u);
        return (lane + delta < 32u) ? from_warp : from_halo;
    };

    const uint32_t g1 = amin(amin(a0, a1), amin(a2, a3));
    const uint32_t hg1 = amin(amin(ha0, ha1), amin(ha2, ha3));

    uint32_t g2 = g1;
    uint32_t hg2 = hg1;
    if constexpr (mid >= 2u) {
        g2 = amin(g1, shfl_pair(g1, hg1, 1u));
        hg2 = amin(hg1, __shfl_down_sync(full_warp, hg1, 1u));
    }
    uint32_t g4 = g2;
    uint32_t hg4 = hg2;
    if constexpr (mid >= 4u) {
        g4 = amin(g2, shfl_pair(g2, hg2, 2u));
        hg4 = amin(hg2, __shfl_down_sync(full_warp, hg2, 2u));
    }
    uint32_t g8 = g4;
    uint32_t hg8 = hg4;
    if constexpr (mid >= 8u) {
        g8 = amin(g4, shfl_pair(g4, hg4, 4u));
        hg8 = amin(hg4, __shfl_down_sync(full_warp, hg4, 4u));
    }
    uint32_t g16 = g8;
    uint32_t hg16 = hg8;
    if constexpr (mid >= 16u) {
        g16 = amin(g8, shfl_pair(g8, hg8, 8u));
        hg16 = amin(hg8, __shfl_down_sync(full_warp, hg8, 8u));
    }

    uint32_t common = a3;
    uint32_t off = 1u;
    if constexpr ((mid & 1u) != 0u) {
        common = amin(common, shfl_pair(g1, hg1, off));
        off += 1u;
    }
    if constexpr ((mid & 2u) != 0u) {
        common = amin(common, shfl_pair(g2, hg2, off));
        off += 2u;
    }
    if constexpr ((mid & 4u) != 0u) {
        common = amin(common, shfl_pair(g4, hg4, off));
        off += 4u;
    }
    if constexpr ((mid & 8u) != 0u) {
        common = amin(common, shfl_pair(g8, hg8, off));
        off += 8u;
    }
    if constexpr ((mid & 16u) != 0u) {
        common = amin(common, shfl_pair(g16, hg16, off));
        off += 16u;
    }

    const uint32_t h2 = a2;
    const uint32_t h1 = amin(h2, a1);
    const uint32_t h0 = amin(h1, a0);

    if constexpr (rem == 0u) {
        const uint32_t p0 = a0;
        const uint32_t p1 = amin(p0, a1);
        const uint32_t p2 = amin(p1, a2);
        const uint32_t hp0 = ha0;
        const uint32_t hp1 = amin(hp0, ha1);
        const uint32_t hp2 = amin(hp1, ha2);
        const uint32_t tail1 = shfl_pair(p0, hp0, full_groups);
        const uint32_t tail2 = shfl_pair(p1, hp1, full_groups);
        const uint32_t tail3 = shfl_pair(p2, hp2, full_groups);
        smallest[0] = amin(common, h0);
        smallest[1] = amin(common, amin(h1, tail1));
        smallest[2] = amin(common, amin(h2, tail2));
        smallest[3] = amin(common, tail3);
    } else if constexpr (rem == 1u) {
        const uint32_t t0 = shfl_pair(a0, ha0, full_groups);
        const uint32_t t1 = shfl_pair(a1, ha1, full_groups);
        const uint32_t t2 = shfl_pair(a2, ha2, full_groups);
        const uint32_t tg = shfl_pair(g1, hg1, full_groups);
        const uint32_t c0 = amin(common, t0);
        smallest[0] = amin(c0, h0);
        smallest[1] = amin(c0, amin(h1, t1));
        smallest[2] = amin(c0, amin(h2, amin(t1, t2)));
        smallest[3] = amin(common, tg);
    } else if constexpr (rem == 2u) {
        const uint32_t p1 = amin(a0, a1);
        const uint32_t p2 = amin(p1, a2);
        const uint32_t hp1 = amin(ha0, ha1);
        const uint32_t hp2 = amin(hp1, ha2);
        const uint32_t t01 = shfl_pair(p1, hp1, full_groups);
        const uint32_t t012 = shfl_pair(p2, hp2, full_groups);
        const uint32_t tg = shfl_pair(g1, hg1, full_groups);
        const uint32_t u0 = shfl_pair(a0, ha0, full_groups + 1u);
        const uint32_t cg = amin(common, tg);
        smallest[0] = amin(amin(common, t01), h0);
        smallest[1] = amin(amin(common, t012), h1);
        smallest[2] = amin(cg, h2);
        smallest[3] = amin(cg, u0);
    } else {
        const uint32_t p2 = amin(amin(a0, a1), a2);
        const uint32_t hp2 = amin(amin(ha0, ha1), ha2);
        const uint32_t t012 = shfl_pair(p2, hp2, full_groups);
        const uint32_t tg = shfl_pair(g1, hg1, full_groups);
        const uint32_t u0 = shfl_pair(a0, ha0, full_groups + 1u);
        const uint32_t u01 = shfl_pair(amin(a0, a1), amin(ha0, ha1), full_groups + 1u);
        const uint32_t cg = amin(common, tg);
        smallest[0] = amin(amin(common, t012), h0);
        smallest[1] = amin(cg, h1);
        smallest[2] = amin(cg, amin(h2, u0));
        smallest[3] = amin(cg, u01);
    }
}

/// @brief Computes @p Count consecutive k-mer anchor offsets purely via warp shuffles.
template <typename Config, uint32_t Count, typename TileElem>
__device__ __forceinline__ void warp_consecutive_kmer_anchor_offsets(
    const packed_kmer_t<Config>* kmers,
    const TileElem* tile,
    uint32_t* anchor_offsets,
    packed_kmer_t<Config>* rc_first_out = nullptr,
    packed_kmer_t<Config>* rc_last_out = nullptr
) {
    constexpr uint32_t width = Config::anchorWidth;
    constexpr uint32_t span = Config::anchorSpan;
    constexpr uint32_t num_halo = (span + 2u) / 4u;
    constexpr uint32_t block_anchors = Config::cudaBlockSize * Count + span - 1u;
    static_assert(Count == 4, "Warp shuffle anchor reduction requires Count == 4");
    static_assert(num_halo <= 32u, "Warp halo exceeds 32 lanes");
    static_assert(block_anchors <= kAnchorPositionMask + 1u, "Anchor positions overflow");

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t first = threadIdx.x * Count;
    const auto own_key = [&](uint32_t i) {
        const uint64_t anchor = i < span
                                    ? extractPackedSubwindow<Config, width, Config::k>(kmers[0], i)
                                    : pack_kmer_from_tile<Config, width>(tile, first + i);
        return anchor_rank_key<Config>(anchor);
    };
    const uint32_t k0 = own_key(0);
    const uint32_t k1 = own_key(1);
    const uint32_t k2 = own_key(2);
    const uint32_t k3 = own_key(3);

    const uint32_t warp_halo_base = ((threadIdx.x & ~31u) + 32u) * Count;
    const uint32_t hbase = warp_halo_base + lane * 4u;
    uint32_t hk0 = ~uint32_t{0};
    uint32_t hk1 = ~uint32_t{0};
    uint32_t hk2 = ~uint32_t{0};
    uint32_t hk3 = ~uint32_t{0};
    bool hhas0 = false;
    bool hhas1 = false;
    bool hhas2 = false;
    bool hhas3 = false;
    if (lane < num_halo) {
        hhas0 = (hbase + 0u < block_anchors);
        hhas1 = (hbase + 1u < block_anchors);
        hhas2 = (hbase + 2u < block_anchors);
        hhas3 = (hbase + 3u < block_anchors);
        if (hhas0) {
            hk0 = anchor_rank_key<Config>(pack_kmer_from_tile<Config, width>(tile, hbase + 0u));
        }
        if (hhas1) {
            hk1 = anchor_rank_key<Config>(pack_kmer_from_tile<Config, width>(tile, hbase + 1u));
        }
        if (hhas2) {
            hk2 = anchor_rank_key<Config>(pack_kmer_from_tile<Config, width>(tile, hbase + 2u));
        }
        if (hhas3) {
            hk3 = anchor_rank_key<Config>(pack_kmer_from_tile<Config, width>(tile, hbase + 3u));
        }
    }

    uint32_t smallest_l[Count];
    warp_reduce_anchor_pass<Config, Count>(
        k0 | (first + 0u),
        k1 | (first + 1u),
        k2 | (first + 2u),
        k3 | (first + 3u),
        hhas0 ? (hk0 | (hbase + 0u)) : ~uint32_t{0},
        hhas1 ? (hk1 | (hbase + 1u)) : ~uint32_t{0},
        hhas2 ? (hk2 | (hbase + 2u)) : ~uint32_t{0},
        hhas3 ? (hk3 | (hbase + 3u)) : ~uint32_t{0},
        smallest_l
    );

    if constexpr (Config::canonical) {
        uint32_t smallest_r[Count];
        warp_reduce_anchor_pass<Config, Count>(
            k0 | (kAnchorPositionMask - (first + 0u)),
            k1 | (kAnchorPositionMask - (first + 1u)),
            k2 | (kAnchorPositionMask - (first + 2u)),
            k3 | (kAnchorPositionMask - (first + 3u)),
            hhas0 ? (hk0 | (kAnchorPositionMask - (hbase + 0u))) : ~uint32_t{0},
            hhas1 ? (hk1 | (kAnchorPositionMask - (hbase + 1u))) : ~uint32_t{0},
            hhas2 ? (hk2 | (kAnchorPositionMask - (hbase + 2u))) : ~uint32_t{0},
            hhas3 ? (hk3 | (kAnchorPositionMask - (hbase + 3u))) : ~uint32_t{0},
            smallest_r
        );
        auto rc = reverse_complement_dna<Config::k>(kmers[0]);
        if (rc_first_out != nullptr) {
            *rc_first_out = rc;
        }
        _Pragma("unroll")
        for (uint32_t i = 0; i < Count; ++i) {
            if (i > 0u) {
                rc = slide_reverse_complement_dna<Config::k>(rc, packed_kmer_low_u64(kmers[i]));
            }
            const bool is_fwd = kmers[i] < rc;
            const uint32_t pos =
                is_fwd ? (smallest_l[i] & kAnchorPositionMask)
                       : (kAnchorPositionMask - (smallest_r[i] & kAnchorPositionMask));
            anchor_offsets[i] = pos - first - i;
        }
        if (rc_last_out != nullptr) {
            *rc_last_out = rc;
        }
    } else {
        _Pragma("unroll")
        for (uint32_t i = 0; i < Count; ++i) {
            anchor_offsets[i] = (smallest_l[i] & kAnchorPositionMask) - first - i;
        }
    }
}

/// @brief Per-thread anchor head-suffix mins + 4th anchor kept in registers across __syncthreads().
template <bool Canonical>
struct OwnAnchorHead {
    uint4 left;
};

template <>
struct OwnAnchorHead<true> {
    uint4 left;
    uint4 right;
};

/**
 * @brief Ranks every anchor of a block's k-mers once into @p ranks and returns this thread's
 * suffix-reduced head anchors (@c {h0, h1, h2, own_w}) in registers.
 *
 * Thread @c t holds the k-mers at @c t * Count and ranks the first @p Count anchors of
 * its first k-mer. The last warp also ranks the anchors past the block from @p tile.
 * Every thread of the block must call this together.
 */
template <typename Config, uint32_t Count, typename TileElem>
__device__ __forceinline__ OwnAnchorHead<Config::canonical> rank_block_anchors(
    packed_kmer_t<Config> first_kmer,
    const TileElem* tile,
    BlockAnchorRanks<Config, Count>& ranks
) {
    constexpr uint32_t width = Config::anchorWidth;
    constexpr uint32_t span = Config::anchorSpan;
    constexpr uint32_t block_anchors = Config::cudaBlockSize * Count + span - 1;
    static_assert(Count == 4, "A thread writes its ranks as one vector");
    static_assert(span <= 96, "The last warp ranks the anchors past the block");
    static_assert(block_anchors <= kAnchorPositionMask + 1, "Anchor positions overflow");

    const uint32_t first = threadIdx.x * Count;
    const auto own_key = [&](uint32_t i) {
        // A short anchor span leaves the thread's last anchors outside its first k-mer.
        const uint64_t anchor =
            i < span ? extractPackedSubwindow<Config, width, Config::k>(first_kmer, i)
                     : pack_kmer_from_tile<Config, width>(tile, first + i);
        return anchor_rank_key<Config>(anchor);
    };
    const uint32_t k0 = own_key(0);
    const uint32_t k1 = own_key(1);
    const uint32_t k2 = own_key(2);
    const uint32_t k3 = own_key(3);
    const uint4 own_left =
        make_uint4(k0 | (first + 0u), k1 | (first + 1u), k2 | (first + 2u), k3 | (first + 3u));
    uint4 own_right{};
    if constexpr (Config::canonical) {
        own_right = make_uint4(
            k0 | (kAnchorPositionMask - (first + 0u)),
            k1 | (kAnchorPositionMask - (first + 1u)),
            k2 | (kAnchorPositionMask - (first + 2u)),
            k3 | (kAnchorPositionMask - (first + 3u))
        );
    }

    OwnAnchorHead<Config::canonical> head{};
    if constexpr (BlockAnchorRanks<Config, Count>::useGroupMin) {
        constexpr uint32_t num_groups = BlockAnchorRanks<Config, Count>::numGroups;
        auto write_slot =
            [&](auto& storage, uint32_t slot, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
                const uint32_t p1 = min(a0, a1);
                const uint32_t p2 = min(p1, a2);
                storage.data[0][slot] = a0;
                storage.data[1][slot] = p1;
                storage.data[2][slot] = p2;
                storage.data[3][slot] = min(p2, a3);
                return make_uint4(p2, min(a1, a2), a2, a3);
            };
        head.left =
            write_slot(ranks.left, threadIdx.x, own_left.x, own_left.y, own_left.z, own_left.w);
        if constexpr (Config::canonical) {
            head.right = write_slot(
                ranks.right, threadIdx.x, own_right.x, own_right.y, own_right.z, own_right.w
            );
        }
        const uint32_t past = threadIdx.x - (Config::cudaBlockSize - 32);
        if (past < num_groups) {
            const uint32_t slot = Config::cudaBlockSize + past;
            const uint32_t base = slot * 4u;
            const bool has3 = (past + 1u < num_groups);
            const uint32_t pk0 =
                anchor_rank_key<Config>(pack_kmer_from_tile<Config, width>(tile, base + 0u));
            const uint32_t pk1 =
                anchor_rank_key<Config>(pack_kmer_from_tile<Config, width>(tile, base + 1u));
            const uint32_t pk2 =
                anchor_rank_key<Config>(pack_kmer_from_tile<Config, width>(tile, base + 2u));
            const uint32_t pk3 =
                has3 ? anchor_rank_key<Config>(pack_kmer_from_tile<Config, width>(tile, base + 3u))
                     : ~uint32_t{0};
            const uint32_t a0 = pk0 | (base + 0u);
            const uint32_t a1 = pk1 | (base + 1u);
            const uint32_t a2 = pk2 | (base + 2u);
            const uint32_t a3 = has3 ? (pk3 | (base + 3u)) : ~uint32_t{0};
            (void)write_slot(ranks.left, slot, a0, a1, a2, a3);
            if constexpr (Config::canonical) {
                const uint32_t r0 = pk0 | (kAnchorPositionMask - (base + 0u));
                const uint32_t r1 = pk1 | (kAnchorPositionMask - (base + 1u));
                const uint32_t r2 = pk2 | (kAnchorPositionMask - (base + 2u));
                const uint32_t r3 =
                    has3 ? (pk3 | (kAnchorPositionMask - (base + 3u))) : ~uint32_t{0};
                (void)write_slot(ranks.right, slot, r0, r1, r2, r3);
            }
        }
    } else {
        ranks.left.vectors[threadIdx.x] = own_left;
        head.left = own_left;
        if constexpr (Config::canonical) {
            ranks.right.vectors[threadIdx.x] = own_right;
            head.right = own_right;
        }
        if (threadIdx.x >= Config::cudaBlockSize - 32u) {
            const uint32_t past = threadIdx.x - (Config::cudaBlockSize - 32u);
            for (uint32_t p = past; p < span - 1u; p += 32u) {
                const uint32_t position = Config::cudaBlockSize * Count + p;
                const uint32_t pk =
                    anchor_rank_key<Config>(pack_kmer_from_tile<Config, width>(tile, position));
                reinterpret_cast<uint32_t*>(ranks.left.vectors)[position] = pk | position;
                if constexpr (Config::canonical) {
                    reinterpret_cast<uint32_t*>(ranks.right.vectors)[position] =
                        pk | (kAnchorPositionMask - position);
                }
            }
        }
    }
    __syncthreads();
    return head;
}

/// @brief Reduces one rank table (leftmost or rightmost) to per-k-mer smallest ranks.
template <typename Config, uint32_t Count>
__device__ __forceinline__ void reduce_anchor_ranks(
    uint4 own_head,
    uint32_t* smallest,
    const typename BlockAnchorRanks<Config, Count>::Storage& storage
) {
    constexpr uint32_t span = Config::anchorSpan;
    if constexpr (BlockAnchorRanks<Config, Count>::useGroupMin) {
        constexpr uint32_t num_groups = BlockAnchorRanks<Config, Count>::numGroups;
        // Balanced reduction over own_w + group_min[t+1 .. t+num_groups-1].
        uint32_t common = own_head.w;
        _Pragma("unroll")
        for (uint32_t g = 1u; g < num_groups; ++g) {
            common = min(common, storage.data[3][threadIdx.x + g]);
        }
        const uint32_t tail1 = storage.data[0][threadIdx.x + num_groups];
        const uint32_t tail2 = storage.data[1][threadIdx.x + num_groups];
        const uint32_t tail3 = storage.data[2][threadIdx.x + num_groups];
        smallest[0] = min(common, own_head.x);
        smallest[1] = min(common, min(own_head.y, tail1));
        smallest[2] = min(common, min(own_head.z, tail2));
        smallest[3] = min(common, tail3);
    } else {
        constexpr uint32_t thread_ranks = BlockAnchorRanks<Config, Count>::threadRanks;
        constexpr uint32_t no_anchor = ~uint32_t{0};

        uint32_t rank[thread_ranks];
        _Pragma("unroll")
        for (uint32_t v = 0; v < thread_ranks / 4; ++v) {
            const uint4 four = storage.vectors[threadIdx.x + v];
            rank[4 * v + 0] = four.x;
            rank[4 * v + 1] = four.y;
            rank[4 * v + 2] = four.z;
            rank[4 * v + 3] = four.w;
        }

        if constexpr (span >= Count) {
            // Window i covers rank[i, Count - 1) + rank[Count - 1, span) + rank[span, span + i).
            uint32_t common = rank[Count - 1];
            _Pragma("unroll")
            for (uint32_t p = Count; p < span; ++p) {
                common = min(common, rank[p]);
            }
            uint32_t head[Count];
            head[Count - 1] = no_anchor;
            _Pragma("unroll")
            for (uint32_t i = Count - 1; i > 0; --i) {
                head[i - 1] = min(head[i], rank[i - 1]);
            }
            uint32_t tail = no_anchor;
            _Pragma("unroll")
            for (uint32_t i = 0; i < Count; ++i) {
                if (i > 0) {
                    tail = min(tail, rank[span + i - 1]);
                }
                smallest[i] = min(common, min(head[i], tail));
            }
        } else {
            _Pragma("unroll")
            for (uint32_t i = 0; i < Count; ++i) {
                smallest[i] = no_anchor;
                _Pragma("unroll")
                for (uint32_t p = 0; p < span; ++p) {
                    smallest[i] = min(smallest[i], rank[i + p]);
                }
            }
        }
    }
}

/**
 * @brief Computes each k-mer's @ref packed_kmer_anchor_offset for @p Count consecutive k-mers.
 */
template <typename Config, uint32_t Count>
__device__ __forceinline__ void consecutive_kmer_anchor_offsets(
    OwnAnchorHead<Config::canonical> own_head,
    const packed_kmer_t<Config>* kmers,
    uint32_t* anchor_offsets,
    const BlockAnchorRanks<Config, Count>& ranks,
    packed_kmer_t<Config>* rc_first_out = nullptr,
    packed_kmer_t<Config>* rc_last_out = nullptr
) {
    if constexpr (Config::canonical) {
        uint32_t smallest_l[Count];
        uint32_t smallest_r[Count];
        reduce_anchor_ranks<Config, Count>(own_head.left, smallest_l, ranks.left);
        reduce_anchor_ranks<Config, Count>(own_head.right, smallest_r, ranks.right);
        auto rc = reverse_complement_dna<Config::k>(kmers[0]);
        if (rc_first_out != nullptr) {
            *rc_first_out = rc;
        }
        _Pragma("unroll")
        for (uint32_t i = 0; i < Count; ++i) {
            if (i > 0u) {
                rc = slide_reverse_complement_dna<Config::k>(rc, packed_kmer_low_u64(kmers[i]));
            }
            const bool is_fwd = kmers[i] < rc;
            const uint32_t pos =
                is_fwd ? (smallest_l[i] & kAnchorPositionMask)
                       : (kAnchorPositionMask - (smallest_r[i] & kAnchorPositionMask));
            anchor_offsets[i] = pos - threadIdx.x * Count - i;
        }
        if (rc_last_out != nullptr) {
            *rc_last_out = rc;
        }
    } else {
        uint32_t smallest[Count];
        reduce_anchor_ranks<Config, Count>(own_head.left, smallest, ranks.left);
        _Pragma("unroll")
        for (uint32_t i = 0; i < Count; ++i) {
            anchor_offsets[i] = (smallest[i] & kAnchorPositionMask) - threadIdx.x * Count - i;
        }
    }
}

/**
 * @brief Hashes of the m-mers that select the shards of @p Count consecutive k-mers.
 *
 * Each k-mer takes the m-mer that starts at the offset of its smallest anchor, modulo
 * @c minimizerSpan (@ref Config::anchorWidth).
 */
template <typename Config, uint32_t Count>
__device__ __forceinline__ void consecutive_kmer_minimizer_hashes(
    OwnAnchorHead<Config::canonical> own_head,
    const packed_kmer_t<Config>* kmers,
    uint64_t* minimizers,
    uint32_t* anchor_offsets,
    const BlockAnchorRanks<Config, Count>& ranks
) {
    consecutive_kmer_anchor_offsets<Config, Count>(own_head, kmers, anchor_offsets, ranks);
    _Pragma("unroll")
    for (uint32_t i = 0; i < Count; ++i) {
        minimizers[i] = sampled_window_hash<Config, Config::m>(kmers[i], anchor_offsets[i]);
    }
}

/// @brief Hash of the m-mer that selects the shard of a packed k-mer.
template <typename Config>
[[nodiscard]] __device__ __forceinline__ uint64_t
packed_kmer_minimizer_hash(packed_kmer_t<Config> packed_kmer) {
    return sampled_window_hash<Config, Config::m>(
        packed_kmer, packed_kmer_anchor_offset<Config>(packed_kmer)
    );
}

/// @brief Warp shuffle helper for both 64-bit and 128-bit packed k-mers.
__device__ __forceinline__ uint64_t shfl_packed_kmer(uint32_t mask, uint64_t val, int src_lane) {
    return __shfl_sync(mask, val, src_lane);
}

__device__ __forceinline__ PackedKmer128
shfl_packed_kmer(uint32_t mask, PackedKmer128 val, int src_lane) {
    return {__shfl_sync(mask, val.hi, src_lane), __shfl_sync(mask, val.lo, src_lane)};
}

/// @brief Compact register window holding @c Config::findereSpan + Count - 1 s-mer keys.
///
/// For @c H=1 (8-bit keys) and @c H=2 (16-bit keys), packs 4 or 2 keys per @c uint32_t so
/// warp-shared findere uses 4x or 2x fewer shuffles and live registers. A wide shard's
/// @c H=1 keys carry a block select bit and take 16 bits.
template <typename Config, uint32_t Count>
struct SmerKeyWindow {
    using block_type = filter_block<Config>;
    using key_type = typename block_type::smer_key;
    static constexpr uint32_t span = Config::findereSpan;
    static constexpr uint32_t total = span + Count - 1;
    static constexpr uint32_t packed_key_bits = !block_type::packedKeys ? 32u
                                                : (Config::hashCount == 1 && !Config::wideShards)
                                                    ? 8u
                                                    : (Config::hashCount <= 2 ? 16u : 32u);
    static constexpr uint32_t keys_per_word = (packed_key_bits == 8 && Count % 4 == 0)    ? 4u
                                              : (packed_key_bits == 16 && Count % 2 == 0) ? 2u
                                                                                          : 1u;
    static constexpr uint32_t key_bits = 32u / keys_per_word;
    static constexpr uint32_t local_words = Count / keys_per_word;
    static constexpr uint32_t total_words = (total + keys_per_word - 1) / keys_per_word;

    key_type words[total_words];

    [[nodiscard]] __device__ __forceinline__ key_type operator[](uint32_t index) const {
        if constexpr (keys_per_word == 1) {
            return words[index];
        } else {
            constexpr uint32_t mask = (uint32_t{1} << key_bits) - 1u;
            const uint32_t w = words[index / keys_per_word];
            const uint32_t shift = (index % keys_per_word) * key_bits;
            return (w >> shift) & mask;
        }
    }
};

/// @brief Keys of the @c findereSpan + Count - 1 s-mers of @p Count consecutive k-mers.
///
/// Each lane hashes its own @p Count s-mers; the @c findereSpan - 1 trailing s-mers past
/// the warp come from lane 31's last k-mer and are hashed in parallel by the low lanes,
/// then exchanged across the warp via shuffles. Every lane of the warp must call this
/// together.
template <typename Config, uint32_t Count>
__device__ __forceinline__ void consecutive_kmer_smer_keys(
    const packed_kmer_t<Config>* kmers,
    SmerKeyWindow<Config, Count>& smer_keys,
    const packed_kmer_t<Config>* rc_first = nullptr,
    const packed_kmer_t<Config>* rc_last = nullptr
) {
    using Window = SmerKeyWindow<Config, Count>;
    using smer_key_t = typename Window::key_type;
    constexpr uint32_t full_warp = 0xFFFFFFFFu;
    constexpr uint32_t span = Config::findereSpan;
    constexpr uint32_t K = Window::keys_per_word;
    constexpr uint32_t key_bits = Window::key_bits;
    constexpr uint32_t local_words = Window::local_words;
    constexpr uint32_t total_words = Window::total_words;
    static_assert(span <= 65, "Warp tail s-mers must fit in at most two warp passes");

    auto extract_local_smer = [&](uint32_t i) -> packed_smer_t<Config> {
        if constexpr (span > 1) {
            if (i < span) {
                return extractPackedSubwindow<Config, Config::s, Config::k>(kmers[0], i);
            }
            return extractPackedSubwindow<Config, Config::s, Config::k>(
                kmers[i - span + 1], span - 1
            );
        } else {
            return extractPackedSubwindow<Config, Config::s, Config::k>(kmers[i], 0);
        }
    };

    packed_smer_t<Config> rc_smer{};
    if constexpr (Config::canonical) {
        if constexpr (std::same_as<packed_kmer_t<Config>, uint64_t>) {
            rc_smer = (rc_first != nullptr)
                          ? (*rc_first & packedWindowMask<Config, Config::s>())
                          : reverse_complement_dna<Config::s>(extract_local_smer(0));
        } else {
            rc_smer = reverse_complement_dna<Config::s>(extract_local_smer(0));
        }
    }

    auto compute_local = [&](uint32_t i) -> smer_key_t {
        packed_smer_t<Config> smer = extract_local_smer(i);
        if constexpr (Config::canonical) {
            if (i > 0u) {
                rc_smer =
                    slide_reverse_complement_dna<Config::s>(rc_smer, packed_kmer_low_u64(smer));
            }
            if (rc_smer < smer) {
                smer = rc_smer;
            }
        }
        return filter_block<Config>::smerKey(smer_hash64(smer));
    };

    _Pragma("unroll")
    for (uint32_t w = 0; w < local_words; ++w) {
        smer_key_t packed = 0;
        _Pragma("unroll")
        for (uint32_t j = 0; j < K; ++j) {
            const smer_key_t key = compute_local(w * K + j);
            if constexpr (K == 1) {
                packed = key;
            } else {
                packed |= key << (j * key_bits);
            }
        }
        // The compiler otherwise rebuilds keys from the hash at every test of them.
        if constexpr (sizeof(packed) == 4) {
            asm("" : "+r"(packed));
        }
        smer_keys.words[w] = packed;
    }

    if constexpr (span > 1) {
        const uint32_t lane = threadIdx.x & 31u;
        // Lane 31's last k-mer starts at warp_base + 32*Count - 1, so its offsets 1..span-1
        // are exactly the span-1 s-mers past the warp's own Count*32 s-mers.
        const packed_kmer_t<Config> warp_last_kmer =
            shfl_packed_kmer(full_warp, kmers[Count - 1], 31);
        packed_kmer_t<Config> warp_last_rc{};
        const bool have_last_rc = Config::canonical &&
                                  std::same_as<packed_kmer_t<Config>, uint64_t> &&
                                  (rc_last != nullptr);
        if constexpr (Config::canonical && std::same_as<packed_kmer_t<Config>, uint64_t>) {
            if (rc_last != nullptr) {
                warp_last_rc = shfl_packed_kmer(full_warp, *rc_last, 31);
            }
        }
        auto tail_smer_hash = [&](uint32_t off) -> uint64_t {
            if constexpr (Config::canonical && std::same_as<packed_kmer_t<Config>, uint64_t>) {
                if (have_last_rc) {
                    return packed_kmer_smer_hash_from_rc<Config>(warp_last_kmer, warp_last_rc, off);
                }
            }
            return packed_kmer_smer_hash<Config>(warp_last_kmer, off);
        };
        if constexpr (span <= 33) {
            smer_key_t tail_word{};
            if (lane < span - 1) {
                tail_word = filter_block<Config>::smerKey(tail_smer_hash(lane + 1));
            }
            if constexpr (K >= 2) {
                tail_word |= __shfl_down_sync(full_warp, tail_word, 1) << key_bits;
            }
            if constexpr (K == 4) {
                tail_word |= __shfl_down_sync(full_warp, tail_word, 2) << (2u * key_bits);
            }

            _Pragma("unroll")
            for (uint32_t w = local_words; w < total_words; ++w) {
                const uint32_t delta = w / local_words;
                const uint32_t src_w = w % local_words;
                const smer_key_t from_next =
                    __shfl_down_sync(full_warp, smer_keys.words[src_w], delta);
                const uint32_t tail_lane = (lane + delta - 32u) * Count + src_w * K;
                const smer_key_t from_tail = __shfl_sync(full_warp, tail_word, tail_lane);
                smer_keys.words[w] = (lane + delta < 32u) ? from_next : from_tail;
            }
        } else {
            smer_key_t tail0 = filter_block<Config>::smerKey(tail_smer_hash(lane + 1));
            smer_key_t tail1{};
            if (lane + 32u < span - 1u) {
                tail1 = filter_block<Config>::smerKey(tail_smer_hash(lane + 33u));
            }
            if constexpr (K >= 2) {
                const smer_key_t t1_0 = __shfl_sync(full_warp, tail1, 0);
                const smer_key_t t0_d1 = __shfl_down_sync(full_warp, tail0, 1);
                const smer_key_t t1_d1 = __shfl_down_sync(full_warp, tail1, 1);
                tail0 |= ((lane < 31u) ? t0_d1 : t1_0) << key_bits;
                tail1 |= t1_d1 << key_bits;
            }
            if constexpr (K == 4) {
                const smer_key_t t1_0 = __shfl_sync(full_warp, tail1, 0);
                const smer_key_t t1_1 = __shfl_sync(full_warp, tail1, 1);
                const smer_key_t t0_d2 = __shfl_down_sync(full_warp, tail0, 2);
                const smer_key_t t1_d2 = __shfl_down_sync(full_warp, tail1, 2);
                const smer_key_t hi_t0 = (lane < 30u) ? t0_d2 : ((lane == 30u) ? t1_0 : t1_1);
                tail0 |= hi_t0 << (2u * key_bits);
                tail1 |= t1_d2 << (2u * key_bits);
            }
            _Pragma("unroll")
            for (uint32_t w = local_words; w < total_words; ++w) {
                const uint32_t delta = w / local_words;
                const uint32_t src_w = w % local_words;
                const smer_key_t from_next =
                    __shfl_down_sync(full_warp, smer_keys.words[src_w], delta);
                const uint32_t tail_lane = (lane + delta - 32u) * Count + src_w * K;
                const smer_key_t from_tail0 = __shfl_sync(full_warp, tail0, tail_lane & 31u);
                const smer_key_t from_tail1 = __shfl_sync(full_warp, tail1, tail_lane & 31u);
                const smer_key_t from_tail = (tail_lane < 32u) ? from_tail0 : from_tail1;
                smer_keys.words[w] = (lane + delta < 32u) ? from_next : from_tail;
            }
        }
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
 * @brief Encodes a block's ASCII DNA slice into 8-base packed @c uint32_t cells.
 *
 * Each cell holds 8 two-bit bases (A=0, C=1, T=2, G=3, matching @ref DnaAlphabet) in bits
 * 15:0 and 8 invalid-base flags in bits 23:16.
 *
 * @return @c true when every encoded base in the tile is valid.
 */
template <typename Config>
__device__ __forceinline__ bool prepare_packed_dna_cell_tile(
    const char* sequence,
    uint64_t block_start_kmer,
    uint64_t block_kmers,
    uint32_t* cells
) {
    const uint64_t tile_bases = block_kmers + Config::k - 1;
    const uint32_t num_cells = static_cast<uint32_t>((tile_bases + 7u) / 8u);
    const uint32_t total_cells = num_cells + 4u;
    const char* tile_seq = sequence + block_start_kmer;
    const bool aligned8 = (reinterpret_cast<uintptr_t>(tile_seq) & 7u) == 0u;

    bool local_invalid_base = false;
    for (uint32_t cell = threadIdx.x; cell < total_cells; cell += Config::cudaBlockSize) {
        if (cell >= num_cells) {
            cells[cell] = 0x00FF0000u;
            continue;
        }
        const uint32_t pos = cell * 8u;
        uint32_t ascii[2] = {0u, 0u};
        if (aligned8 && pos + 7u < tile_bases) {
            const uint2 v = *reinterpret_cast<const uint2*>(tile_seq + pos);
            ascii[0] = v.x;
            ascii[1] = v.y;
        } else {
            _Pragma("unroll")
            for (uint32_t j = 0; j < 8u; ++j) {
                const uint8_t b = (pos + j < tile_bases) ? static_cast<uint8_t>(tile_seq[pos + j])
                                                         : uint8_t{0xFF};
                ascii[j / 4u] |= static_cast<uint32_t>(b) << (8u * (j % 4u));
            }
        }
        uint32_t packed = 0u;
        uint32_t bad = 0u;
        _Pragma("unroll")
        for (uint32_t j = 0; j < 2u; ++j) {
            const uint32_t thymine = (ascii[j] & ~(ascii[j] << 1) & 0x04040404u) >> 2;
            const uint32_t norm = (ascii[j] ^ (thymine * 0x11u)) & 0xD9D9D9D9u;
            const uint32_t bad_bytes = __vsetne4(norm, 0x41414141u);
            const uint32_t codes = (ascii[j] >> 1) & 0x03030303u;
            packed = __dp4a(codes, 0x01041040u, packed << 8);
            bad = __dp4a(bad_bytes, 0x08040201u << (4u * j), bad);
        }
        cells[cell] = packed | (bad << 16);
        const uint32_t valid_in_cell =
            (pos + 8u <= tile_bases) ? 0xFFu : ((1u << (tile_bases - pos)) - 1u);
        local_invalid_base |= ((bad & valid_in_cell) != 0u);
    }
    return __syncthreads_count(local_invalid_base) == 0;
}

/// @brief Builds the per-thread validity bitmask from a packed 8-base DNA cell tile in O(1).
template <uint32_t k_stride, typename Config>
__device__ __forceinline__ uint32_t build_stride_kmer_valid_mask(
    uint64_t thread_offset,
    uint64_t block_kmers,
    bool block_all_valid,
    const uint32_t* cells
) {
    uint32_t kmer_valid_mask = 0;
    _Pragma("unroll")
    for (uint32_t s = 0; s < k_stride; ++s) {
        if ((thread_offset + s) < block_kmers) {
            kmer_valid_mask |= (1u << s);
        }
    }

    if (!block_all_valid && kmer_valid_mask != 0u) {
        const uint64_t cell = thread_offset >> 3;
        const uint32_t rem = static_cast<uint32_t>(thread_offset & 7u);
        const uint64_t bad40 = static_cast<uint64_t>(cells[cell] >> 16) |
                               (static_cast<uint64_t>(cells[cell + 1] >> 16) << 8) |
                               (static_cast<uint64_t>(cells[cell + 2] >> 16) << 16) |
                               (static_cast<uint64_t>(cells[cell + 3] >> 16) << 24) |
                               (static_cast<uint64_t>(cells[cell + 4] >> 16) << 32);
        const uint64_t bad = bad40 >> rem;
        constexpr uint64_t kWindowMask = (uint64_t{1} << Config::k) - 1;
        _Pragma("unroll")
        for (uint32_t s = 0; s < k_stride; ++s) {
            if (((bad >> s) & kWindowMask) != 0ULL) {
                kmer_valid_mask &= ~(1u << s);
            }
        }
    }
    return kmer_valid_mask;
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
