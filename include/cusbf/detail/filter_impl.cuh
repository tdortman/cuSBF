#pragma once

#include <cuda/std/algorithm>
#include <cuda/std/bit>
#include <cuda/std/type_traits>

#include <cstdint>

#include <cusbf/config.cuh>
#include <cusbf/detail/filter_common.cuh>

namespace cusbf {

/**
 * @brief One 256-bit filter block stored as an array of Config::blockWordCount words.
 *
 * Each shard is addressed as a unit: a minimizer hash selects the shard,
 * and the s-mer-derived hashes set/test bits within it.
 */
template <typename Config>
struct alignas(32) filter_block {
    static constexpr uint64_t wordCount = Config::blockWordCount;
    static constexpr uint64_t wordBits = Config::wordBits;
    static constexpr int wordBitsLog2 = cuda::std::bit_width(wordBits) - 1;
    static constexpr uint64_t wordsPerSector =
        Config::hashCount < wordCount ? wordCount / Config::hashCount : 1;
    static constexpr int sectorBitsLog2 =
        wordBitsLog2 + static_cast<int>(cuda::std::bit_width(wordsPerSector) - 1);
    static constexpr uint64_t sectorMask = (1ULL << sectorBitsLog2) - 1;
    static constexpr int hashShift = 64 - sectorBitsLog2;
    static constexpr bool useBitSlicing = Config::hashCount * sectorBitsLog2 <= 64;
    /// Top bit of the last word, set once the shard is full and its k-mers spill
    /// (@ref Config::spillLevels). Zero when spilling is off.
    static constexpr uint64_t fullFlag = uint64_t{Config::spillLevels > 0} << (wordBits - 1);

    /// Sector words, hash @c i maps to word @c i % blockWordCount (or a wider sector
    /// when @c hashCount < blockWordCount).
    uint64_t words[wordCount];

    /// Whether an s-mer's bit addresses fit one byte each in a 32-bit key.
    static constexpr bool packedKeys =
        wordCount == 4 &&
        (Config::hashCount == 1 || Config::hashCount == 2 || Config::hashCount == 4);
    /// What an s-mer's bit addresses are read from: packed addresses, or the s-mer hash.
    using smer_key = cuda::std::conditional_t<packedKeys, uint32_t, uint64_t>;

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
        uint64_t address = 0;
        if constexpr (useBitSlicing) {
            address = (baseHash >> (64 - sectorBitsLog2 * (HashIndex + 1))) & sectorMask;
        } else {
            address = (baseHash * detail::multiplicativeSaltLiteral<HashIndex>()) >> hashShift;
        }
        constexpr bool touches_flag_word = Config::hashCount < wordCount
                                               ? (HashIndex == Config::hashCount - 1)
                                               : (HashIndex % wordCount == wordCount - 1);
        if constexpr (fullFlag != 0 && touches_flag_word) {
            // (sectorBits - 1) * address / sectorBits rounded down, keeping the top bit free.
            address = cuda::std::max(static_cast<uint32_t>(address), 1u) - 1u;
        }
        return address;
    }

    /**
     * @brief Key of the s-mer with hash @p smerHash. Packed, byte @c i holds
     * @ref hashBitAddress for hash index @c i.
     */
    [[nodiscard]] constexpr __host__ __device__ static smer_key smerKey(uint64_t smerHash) {
        if constexpr (packedKeys) {
            const auto high = static_cast<uint32_t>(smerHash >> 32);
            if constexpr (Config::hashCount == 4) {
                uint32_t last = (high << 16) & 0x3F000000u;
                if constexpr (fullFlag != 0) {
                    last -= cuda::std::min(last, 0x01000000u);
                }
                return (high >> 26) | ((high >> 12) & 0x3F00u) | ((high << 2) & 0x3F0000u) | last;
            } else if constexpr (Config::hashCount == 2) {
                const uint32_t a0 = high >> 25;
                uint32_t a1 = (high >> 18) & 0x7Fu;
                if constexpr (fullFlag != 0) {
                    a1 = cuda::std::max(a1, 1u) - 1u;
                }
                return a0 | (a1 << 8);
            } else {
                static_assert(Config::hashCount == 1);
                uint32_t a0 = high >> 24;
                if constexpr (fullFlag != 0) {
                    a0 = cuda::std::max(a0, 1u) - 1u;
                }
                return a0;
            }
        } else {
            return smerHash;
        }
    }

    /// @brief Bit position within its sector for an s-mer key.
    template <uint64_t HashIndex>
    [[nodiscard]] __device__ __forceinline__ static uint32_t sectorizedBitAddress(smer_key key) {
        if constexpr (!packedKeys) {
            return static_cast<uint32_t>(hashBitAddress<HashIndex>(key));
        } else if constexpr (Config::hashCount == 1) {
            return key;
        } else if constexpr (Config::hashCount == 2) {
            if constexpr (HashIndex == 0) {
                return key & 0x7Fu;
            } else {
                return key >> 8;
            }
        } else if constexpr (HashIndex == 3) {
            return key >> 24;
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
