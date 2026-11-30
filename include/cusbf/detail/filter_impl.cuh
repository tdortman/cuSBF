#pragma once

#include <cuda/std/algorithm>
#include <cuda/std/bit>
#include <cuda/std/type_traits>

#include <cstdint>

#include <cusbf/config.cuh>
#include <cusbf/detail/filter_common.cuh>

namespace cusbf {

/**
 * @brief One shard: @ref Config::shardBlocks 256-bit filter blocks of
 * Config::blockWordCount words each.
 *
 * Each shard is addressed as a unit: a minimizer hash selects the shard,
 * and the s-mer-derived hashes set/test bits within one of its filter blocks.
 */
template <typename Config>
struct alignas(32) filter_block {
    static constexpr uint64_t wordCount = Config::blockWordCount;
    static constexpr uint64_t wordBits = Config::wordBits;
    static constexpr int wordBitsLog2 = cuda::std::bit_width(wordBits) - 1;
    static constexpr uint64_t wordsPerSector =
        Config::hashCount == 3
            ? wordCount
            : (Config::hashCount < wordCount ? wordCount / Config::hashCount : 1);
    static constexpr int sectorBitsLog2 =
        wordBitsLog2 + static_cast<int>(cuda::std::bit_width(wordsPerSector) - 1);
    static constexpr uint64_t sectorMask = (1ULL << sectorBitsLog2) - 1;
    static constexpr int hashShift = 64 - sectorBitsLog2;
    static constexpr bool useBitSlicing = Config::hashCount * sectorBitsLog2 <= 64;
    /// Top bit of the last word of every filter block, set once the shard is full and its
    /// k-mers spill (@ref Config::spillLevels). Zero when spilling is off.
    static constexpr uint64_t fullFlag = uint64_t{Config::spillLevels > 0} << (wordBits - 1);

    /// Sector words of each filter block, hash @c i maps to word @c i % blockWordCount (or
    /// a wider sector when @c hashCount < blockWordCount).
    uint64_t words[Config::shardWords];

    /// Whether an s-mer's bit addresses fit one byte each in a 32-bit key.
    static constexpr bool packedKeys =
        wordCount == 4 && (Config::hashCount == 1 || Config::hashCount == 2 ||
                           Config::hashCount == 3 || Config::hashCount == 4);
    /// What an s-mer's bit addresses are read from: packed addresses, or the s-mer hash.
    using smer_key = cuda::std::conditional_t<packedKeys, uint32_t, uint64_t>;
    /// Key bit that picks an s-mer's filter block within a wide shard. It stays within the
    /// 16 bits a key of one or two addresses packs into.
    static constexpr uint32_t blockSelectShift =
        !packedKeys ? 0 : (Config::hashCount <= 2 ? 15 : 31);

    /// @brief Filter block of its shard that holds the bits of the s-mer with @p key.
    [[nodiscard]] constexpr __host__ __device__ static uint32_t smerBlock(smer_key key) {
        if constexpr (Config::wideShards) {
            return static_cast<uint32_t>(key >> blockSelectShift) & 1u;
        } else {
            return 0;
        }
    }

    /**
     * @brief Bit position within the sector of @p HashIndex for @p baseHash.
     *
     * Slices the hash from its top bit down while @c hashCount addresses fit in it,
     * otherwise uses a salted multiply-shift. The top bits of a multiplicative hash are
     * the ones that depend on the whole key.
     * The last sector leaves its top bit to @ref fullFlag when spilling is on.
     */
    template <uint64_t HashIndex>
    [[nodiscard]] constexpr __host__ __device__ static uint64_t hashBitAddress(uint64_t baseHash) {
        static_assert(HashIndex < Config::hashCount, "Hash index out of range");
        if constexpr (Config::hashCount == 3) {
            if constexpr (HashIndex == 0) {
                return baseHash >> 57;
            } else if constexpr (HashIndex == 1) {
                if constexpr (fullFlag != 0) {
                    const uint32_t sample = static_cast<uint32_t>((baseHash >> 41) & 0xFFFFu);
                    return (sample * 127u) >> 16;
                } else {
                    return (baseHash >> 50) & 0x7Fu;
                }
            } else {
                static_assert(HashIndex == 2);
                if constexpr (fullFlag != 0) {
                    const uint32_t sample = static_cast<uint32_t>(baseHash) >> 16;
                    return (sample * 255u) >> 16;
                } else {
                    return (baseHash >> 42) & 0xFFu;
                }
            }
        }
        constexpr bool touches_flag_word = Config::hashCount < wordCount
                                               ? (HashIndex == Config::hashCount - 1)
                                               : (HashIndex % wordCount == wordCount - 1);
        if constexpr (useBitSlicing) {
            if constexpr (fullFlag != 0 && touches_flag_word) {
                // Fast-range onto [0, sectorBits - 1) using unused bits in the high 32 bits,
                // keeping word 3's fullFlag bit free without a 2x hotspot on bit 0.
                constexpr uint32_t avail_hi =
                    32u - static_cast<uint32_t>(sectorBitsLog2) * static_cast<uint32_t>(HashIndex);
                constexpr uint32_t take = avail_hi >= 16u ? 16u : avail_hi;
                constexpr uint32_t shift = 32u + avail_hi - take;
                constexpr uint32_t mask = (uint32_t{1} << take) - 1u;
                const uint32_t sample = static_cast<uint32_t>((baseHash >> shift) & mask);
                return (sample * static_cast<uint32_t>(sectorMask)) >> take;
            }
            return (baseHash >> (64 - sectorBitsLog2 * (HashIndex + 1))) & sectorMask;
        } else {
            const uint64_t prod = baseHash * detail::multiplicativeSaltLiteral<HashIndex>();
            if constexpr (fullFlag != 0 && touches_flag_word) {
                return (static_cast<uint32_t>(prod >> 48) * static_cast<uint32_t>(sectorMask)) >>
                       16;
            }
            return prod >> hashShift;
        }
    }

    /**
     * @brief Key of the s-mer with hash @p smerHash. Packed, byte @c i holds
     * @ref hashBitAddress for hash index @c i, and bit @ref blockSelectShift the filter
     * block of a wide shard: the lowest hash bit, which no packed address reads.
     */
    [[nodiscard]] constexpr __host__ __device__ static smer_key smerKey(uint64_t smerHash) {
        if constexpr (packedKeys) {
            const auto high = static_cast<uint32_t>(smerHash >> 32);
            const uint32_t block = Config::wideShards
                                       ? (static_cast<uint32_t>(smerHash) & 1u) << blockSelectShift
                                       : 0u;
            if constexpr (Config::hashCount == 4) {
                uint32_t last;
                if constexpr (fullFlag != 0) {
                    last = (((high & 0x3FFFu) * 63u) >> 14) << 24;
                } else {
                    last = (high << 16) & 0x3F000000u;
                }
                return (high >> 26) | ((high >> 12) & 0x3F00u) | ((high << 2) & 0x3F0000u) | last |
                       block;
            } else if constexpr (Config::hashCount == 3) {
                const uint32_t a0 = high >> 25;
                uint32_t a1;
                uint32_t a2;
                if constexpr (fullFlag != 0) {
                    a1 = (((high >> 9) & 0xFFFFu) * 127u) >> 16;
                    a2 = ((static_cast<uint32_t>(smerHash) >> 16) * 255u) >> 16;
                } else {
                    a1 = (high >> 18) & 0x7Fu;
                    a2 = (high >> 10) & 0xFFu;
                }
                return a0 | (a1 << 8) | (a2 << 16) | block;
            } else if constexpr (Config::hashCount == 2) {
                const uint32_t a0 = high >> 25;
                uint32_t a1;
                if constexpr (fullFlag != 0) {
                    a1 = (((high >> 9) & 0xFFFFu) * 127u) >> 16;
                } else {
                    a1 = (high >> 18) & 0x7Fu;
                }
                return a0 | (a1 << 8) | block;
            } else {
                static_assert(Config::hashCount == 1);
                if constexpr (fullFlag != 0) {
                    return (((high >> 16) * 255u) >> 16) | block;
                } else {
                    return (high >> 24) | block;
                }
            }
        } else {
            return smerHash;
        }
    }

    /// @brief Bit position within its sector for an s-mer key.
    template <uint64_t HashIndex>
    [[nodiscard]] __device__ __forceinline__ static uint32_t sectorizedBitAddress(smer_key key) {
        // A wide shard's block select bit sits above the last address of a packed key.
        constexpr bool wide = Config::wideShards;
        if constexpr (!packedKeys) {
            return static_cast<uint32_t>(hashBitAddress<HashIndex>(key));
        } else if constexpr (Config::hashCount == 1) {
            return wide ? (key & 0xFFu) : key;
        } else if constexpr (Config::hashCount == 2) {
            if constexpr (HashIndex == 0) {
                return key & 0x7Fu;
            } else {
                return wide ? ((key >> 8) & 0x7Fu) : (key >> 8);
            }
        } else if constexpr (Config::hashCount == 3) {
            if constexpr (HashIndex == 0) {
                return key & 0x7Fu;
            } else if constexpr (HashIndex == 1) {
                return (key >> 8) & 0x7Fu;
            } else {
                return wide ? ((key >> 16) & 0xFFu) : (key >> 16);
            }
        } else if constexpr (HashIndex == 3) {
            return wide ? ((key >> 24) & 0x3Fu) : (key >> 24);
        } else {
            return __byte_perm(key, 0, 0x4440 + HashIndex);
        }
    }

    /**
     * @brief Accumulates Bloom bit masks for all hash indices into four shard words.
     *
     * ORs into the output masks in place, used during insert to build per-k-mer updates.
     */
    __device__ __forceinline__ static void sectorizedKeyToMasks(
        smer_key key,
        uint64_t& mask0,
        uint64_t& mask1,
        uint64_t& mask2,
        uint64_t& mask3
    ) {
        if constexpr (Config::hashCount == 1) {
            const uint32_t addr = sectorizedBitAddress<0>(key);
            const uint64_t bit = uint64_t{1} << (addr & 63u);
            const uint32_t word = addr >> 6;
            if (word == 0) {
                mask0 |= bit;
            } else if (word == 1) {
                mask1 |= bit;
            } else if (word == 2) {
                mask2 |= bit;
            } else {
                mask3 |= bit;
            }
        } else if constexpr (Config::hashCount == 3) {
            const uint32_t a0 = sectorizedBitAddress<0>(key);
            const uint32_t a1 = sectorizedBitAddress<1>(key);
            const uint32_t a2 = sectorizedBitAddress<2>(key);
            const uint64_t b0 = uint64_t{1} << (a0 & 63u);
            const uint64_t b1 = uint64_t{1} << (a1 & 63u);
            const uint64_t b2 = uint64_t{1} << (a2 & 63u);
            if ((a0 & 64u) != 0) {
                mask1 |= b0;
            } else {
                mask0 |= b0;
            }
            if ((a1 & 64u) != 0) {
                mask3 |= b1;
            } else {
                mask2 |= b1;
            }
            const uint32_t w2 = a2 >> 6;
            if (w2 == 0) {
                mask0 |= b2;
            } else if (w2 == 1) {
                mask1 |= b2;
            } else if (w2 == 2) {
                mask2 |= b2;
            } else {
                mask3 |= b2;
            }
        } else if constexpr (Config::hashCount == 2) {
            const uint32_t a0 = sectorizedBitAddress<0>(key);
            const uint32_t a1 = sectorizedBitAddress<1>(key);
            const uint64_t b0 = uint64_t{1} << (a0 & 63u);
            const uint64_t b1 = uint64_t{1} << (a1 & 63u);
            if ((a0 & 64u) != 0) {
                mask1 |= b0;
            } else {
                mask0 |= b0;
            }
            if ((a1 & 64u) != 0) {
                mask3 |= b1;
            } else {
                mask2 |= b1;
            }
        } else {
            detail::forEachHashIndex<Config>(
                [&]<uint64_t HashIndex>(std::integral_constant<uint64_t, HashIndex>) {
                    constexpr uint64_t s = HashIndex % Config::blockWordCount;
                    const uint64_t bit = uint64_t{1} << sectorizedBitAddress<HashIndex>(key);
                    if constexpr (s == 0) {
                        mask0 |= bit;
                    } else if constexpr (s == 1) {
                        mask1 |= bit;
                    } else if constexpr (s == 2) {
                        mask2 |= bit;
                    } else {
                        mask3 |= bit;
                    }
                }
            );
        }
    }
};

}  // namespace cusbf
