#pragma once

#include <cuda_runtime.h>

#include <cuda/std/bit>

#include <cstdint>
#include <limits>
#include <utility>

#include <cusbf/config.cuh>

namespace cusbf::detail {

/// @brief Device functor for bitwise OR reduction (CUB @c WarpReduce).
template <typename T>
struct BitwiseOr {
    __host__ __device__ __forceinline__ T operator()(T lhs, T rhs) const {
        return lhs | rhs;
    }
};

/// @brief K-mers processed per query thread per inner loop iteration.
inline constexpr uint32_t kContainsSequenceStride = 4;

/// @brief K-mers processed per insert thread.
inline constexpr uint32_t kInsertSequenceStride = 4;

/// @brief Sentinel hash value indicating "no valid minimizer found".
inline constexpr uint64_t kInvalidHash = std::numeric_limits<uint64_t>::max();

template <uint64_t Index>
struct SaltLiteral;

template <>
struct SaltLiteral<0> {
    static constexpr uint64_t value = 0x9E37'79B9'7F4A'7C15ULL;
};
template <>
struct SaltLiteral<1> {
    static constexpr uint64_t value = 0xC2B2'AE3D'27D4'EB4FULL;
};
template <>
struct SaltLiteral<2> {
    static constexpr uint64_t value = 0x1656'67B1'9E37'79F9ULL;
};
template <>
struct SaltLiteral<3> {
    static constexpr uint64_t value = 0x85EB'CA77'C2B2'AE63ULL;
};
template <>
struct SaltLiteral<4> {
    static constexpr uint64_t value = 0x27D4'EB2F'1656'67C5ULL;
};
template <>
struct SaltLiteral<5> {
    static constexpr uint64_t value = 0x94D0'49BB'1331'11EFULL;
};
template <>
struct SaltLiteral<6> {
    static constexpr uint64_t value = 0xBF58'476D'1CE4'E5B9ULL;
};
template <>
struct SaltLiteral<7> {
    static constexpr uint64_t value = 0xD6E8'FEB8'6659'FD93ULL;
};
template <>
struct SaltLiteral<8> {
    static constexpr uint64_t value = 0xA076'1D64'78BD'642FULL;
};
template <>
struct SaltLiteral<9> {
    static constexpr uint64_t value = 0xE703'7ED1'A0B4'28DBULL;
};
template <>
struct SaltLiteral<10> {
    static constexpr uint64_t value = 0x8EBC'6AF0'9C88'C6E3ULL;
};
template <>
struct SaltLiteral<11> {
    static constexpr uint64_t value = 0x5899'65CC'7537'4CC3ULL;
};
template <>
struct SaltLiteral<12> {
    static constexpr uint64_t value = 0x1D8E'4E27'C47D'124FULL;
};
template <>
struct SaltLiteral<13> {
    static constexpr uint64_t value = 0xEB44'9C93'FBBE'A6B5ULL;
};
template <>
struct SaltLiteral<14> {
    static constexpr uint64_t value = 0xDB4F'0B91'75AE'2165ULL;
};
template <>
struct SaltLiteral<15> {
    static constexpr uint64_t value = 0xBBE0'56FD'ADE1'4B91ULL;
};

/// @brief Compile-time multiplicative salt for Bloom hash index @p Index.
template <uint64_t Index>
[[nodiscard]] __host__ __device__ __forceinline__ constexpr uint64_t multiplicativeSaltLiteral() {
    static_assert(Index < 16, "Salt index out of range");
    return SaltLiteral<Index>::value;
}

/// @brief Unrolled invocation of @p fn for each Bloom hash index in @p Config.
template <typename Config, typename Fn, uint64_t... HashIndices>
__host__ __device__ __forceinline__ void
forEachHashIndexImpl(Fn&& fn, std::index_sequence<HashIndices...>) {
    (fn(std::integral_constant<uint64_t, HashIndices>{}), ...);
}

/// @brief Invokes @p fn once per Bloom hash index (compile-time unrolled).
template <typename Config, typename Fn>
__host__ __device__ __forceinline__ void forEachHashIndex(Fn&& fn) {
    forEachHashIndexImpl<Config>(
        static_cast<Fn&&>(fn), std::make_index_sequence<Config::hashCount>{}
    );
}

/// @brief Portable 128-bit packed k-mer for k*symbolBits in (64, 128] (DNA k<=64, protein k<=25).
struct PackedKmer128 {
    uint64_t hi{0};
    uint64_t lo{0};

    [[nodiscard]] __host__ __device__ __forceinline__ constexpr bool operator==(
        const PackedKmer128& o
    ) const noexcept {
        return hi == o.hi && lo == o.lo;
    }

    [[nodiscard]] __host__ __device__ __forceinline__ constexpr bool operator<(
        const PackedKmer128& o
    ) const noexcept {
        return (hi < o.hi) || (hi == o.hi && lo < o.lo);
    }

    [[nodiscard]] __host__ __device__ __forceinline__ constexpr PackedKmer128 shl(
        uint32_t shift
    ) const noexcept {
        if (shift == 0u) {
            return *this;
        }
        if (shift >= 64u) {
            return {lo << (shift - 64u), 0ULL};
        }
        return {(hi << shift) | (lo >> (64u - shift)), lo << shift};
    }

    [[nodiscard]] __host__ __device__ __forceinline__ constexpr PackedKmer128 shr(
        uint32_t shift
    ) const noexcept {
        if (shift == 0u) {
            return *this;
        }
        if (shift >= 64u) {
            return {0ULL, hi >> (shift - 64u)};
        }
        return {hi >> shift, (lo >> shift) | (hi << (64u - shift))};
    }

    [[nodiscard]] __host__ __device__ __forceinline__ constexpr uint64_t
    extract_u64(uint32_t shift_right, uint64_t mask) const noexcept {
        if (shift_right == 0u) {
            return lo & mask;
        }
        if (shift_right >= 64u) {
            return (hi >> (shift_right - 64u)) & mask;
        }
        return ((lo >> shift_right) | (hi << (64u - shift_right))) & mask;
    }
};

/// @brief Packed symbol-window storage: @c uint64_t when <= 64 bits, @c PackedKmer128 up to 128
/// bits.
template <typename Config, uint64_t Width>
using packed_window_t =
    cuda::std::conditional_t<(Width * Config::symbolBits <= 64), uint64_t, PackedKmer128>;

/// @brief Packed k-mer storage type: @c uint64_t when <= 64 bits, @c PackedKmer128 up to 128 bits.
template <typename Config>
using packed_kmer_t = packed_window_t<Config, Config::k>;

/// @brief Packed s-mer storage type: @c uint64_t when <= 64 bits, @c PackedKmer128 up to 128 bits.
template <typename Config>
using packed_smer_t = packed_window_t<Config, Config::s>;

/// @brief Masks a 128-bit packed k-mer down to its low @p total_bits bits.
template <uint32_t TotalBits>
[[nodiscard]] __host__ __device__ __forceinline__ constexpr PackedKmer128 mask_packed_kmer128(
    PackedKmer128 x
) noexcept {
    static_assert(TotalBits > 64u && TotalBits <= 128u);
    if constexpr (TotalBits == 128u) {
        return x;
    } else {
        constexpr uint64_t hi_mask = (uint64_t{1} << (TotalBits - 64u)) - 1ULL;
        return {x.hi & hi_mask, x.lo};
    }
}

/// @brief Bit mask retaining the low @c Length symbols of a packed k-mer.
template <typename Config, uint64_t Length>
[[nodiscard]] __host__ __device__ __forceinline__ constexpr uint64_t packedWindowMask() {
    if constexpr (Length * Config::symbolBits >= 64) {
        return std::numeric_limits<uint64_t>::max();
    } else {
        return (uint64_t{1} << (Config::symbolBits * Length)) - 1;
    }
}

/// @brief Extracts an @c m-mer or @c s-mer subwindow from a 64-bit packed k-mer at @p start.
template <typename Config, uint64_t WindowLength, uint64_t K>
[[nodiscard]] __host__ __device__ __forceinline__ constexpr uint64_t
extractPackedSubwindow(uint64_t packed_kmer, uint64_t start) {
    static_assert(WindowLength <= K, "WindowLength must not exceed K");
    return (packed_kmer >> (Config::symbolBits * (K - (start + WindowLength)))) &
           packedWindowMask<Config, WindowLength>();
}

/// @brief Extracts an @c m-mer, @c s-mer, or anchor subwindow (<= 128 bits) from a 128-bit k-mer.
template <typename Config, uint64_t WindowLength, uint64_t K>
[[nodiscard]] __host__ __device__ __forceinline__ constexpr packed_window_t<Config, WindowLength>
extractPackedSubwindow(PackedKmer128 packed_kmer, uint64_t start) {
    static_assert(WindowLength <= K, "WindowLength must not exceed K");
    static_assert(WindowLength * Config::symbolBits <= 128, "Extracted subwindow must fit in 128b");
    const uint32_t shift = static_cast<uint32_t>(Config::symbolBits * (K - (start + WindowLength)));
    if constexpr (WindowLength * Config::symbolBits <= 64) {
        return packed_kmer.extract_u64(shift, packedWindowMask<Config, WindowLength>());
    } else {
        return mask_packed_kmer128<static_cast<uint32_t>(WindowLength * Config::symbolBits)>(
            packed_kmer.shr(shift)
        );
    }
}

/// @brief Low 64 bits of a 64-bit or 128-bit packed k-mer.
[[nodiscard]] __host__ __device__ __forceinline__ constexpr uint64_t packed_kmer_low_u64(
    uint64_t x
) noexcept {
    return x;
}

[[nodiscard]] __host__ __device__ __forceinline__ constexpr uint64_t packed_kmer_low_u64(
    PackedKmer128 x
) noexcept {
    return x.lo;
}

/// @brief Reverse complement of a packed 2-bit DNA window of width @p Width (1..32).
/// Matches @ref DnaAlphabet (A=00 <-> T=10, C=01 <-> G=11, complement = XOR 0b10 per base).
template <uint64_t Width>
[[nodiscard]] __host__ __device__ __forceinline__ uint64_t
reverse_complement_dna(uint64_t x) noexcept {
    static_assert(Width >= 1 && Width <= 32, "64-bit DNA reverse complement requires 1..32 bases");
    if constexpr (Width <= 16) {
        uint32_t r = cuda::std::bit_reverse(static_cast<uint32_t>(x));
        // Swap the 2 bits inside each reversed base pair and complement (XOR 0b10 per base).
        r = ((~r & 0x55555555u) << 1) | ((r >> 1) & 0x55555555u);
        if constexpr (Width < 16) {
            r >>= (32u - 2u * static_cast<uint32_t>(Width));
        }
        return static_cast<uint64_t>(r);
    } else {
        uint64_t r = cuda::std::bit_reverse(x);
        // Swap the 2 bits inside each reversed base pair and complement (XOR 0b10 per base) in one
        // step.
        r = ((~r & 0x5555555555555555ULL) << 1) | ((r >> 1) & 0x5555555555555555ULL);
        if constexpr (Width < 32) {
            r >>= (64u - 2u * static_cast<uint32_t>(Width));
        }
        return r;
    }
}

/// @brief Reverse complement of a 128-bit packed DNA window of width @p Width (33..64).
template <uint64_t Width>
[[nodiscard]] __host__ __device__ __forceinline__ PackedKmer128
reverse_complement_dna(PackedKmer128 x) noexcept {
    static_assert(
        Width > 32 && Width <= 64, "128-bit DNA reverse complement requires 33..64 bases"
    );
    constexpr uint64_t hi_bases = Width - 32;
    const uint64_t rc_lo = reverse_complement_dna<32>(x.lo);
    const uint64_t rc_hi = reverse_complement_dna<hi_bases>(x.hi);
    if constexpr (hi_bases == 32) {
        return {rc_lo, rc_hi};
    } else {
        constexpr uint32_t shift = static_cast<uint32_t>(2u * hi_bases);
        return {rc_lo >> (64u - shift), (rc_lo << shift) | rc_hi};
    }
}

/// @brief Slides a 64-bit reverse-complement DNA window forward by one incoming 2-bit base.
template <uint64_t Width>
[[nodiscard]] __host__ __device__ __forceinline__ uint64_t
slide_reverse_complement_dna(uint64_t rc, uint64_t new_base) noexcept {
    static_assert(Width >= 1 && Width <= 32);
    const uint64_t comp = (new_base & 3ULL) ^ 2ULL;
    return (rc >> 2) | (comp << (2u * static_cast<uint32_t>(Width - 1)));
}

/// @brief Slides a 128-bit reverse-complement DNA window forward by one incoming 2-bit base.
template <uint64_t Width>
[[nodiscard]] __host__ __device__ __forceinline__ PackedKmer128
slide_reverse_complement_dna(PackedKmer128 rc, uint64_t new_base) noexcept {
    static_assert(Width > 32 && Width <= 64);
    constexpr uint32_t hi_shift = static_cast<uint32_t>(2u * (Width - 33));
    const uint64_t comp = (new_base & 3ULL) ^ 2ULL;
    return {(rc.hi >> 2) | (comp << hi_shift), (rc.lo >> 2) | (rc.hi << 62)};
}

/// @brief Canonical form @c min(x, reverse_complement(x)) of a packed DNA window.
template <uint64_t Width, typename T>
[[nodiscard]] __host__ __device__ __forceinline__ T canonical_dna(T x) noexcept {
    const T rc = reverse_complement_dna<Width>(x);
    return (rc < x) ? rc : x;
}

/// @brief 64-bit atomic OR used for sectorized Bloom inserts.
__device__ __forceinline__ void atomicOrWord(uint64_t* ptr, uint64_t value) {
    atomicOr(reinterpret_cast<unsigned long long*>(ptr), static_cast<unsigned long long>(value));
}

}  // namespace cusbf::detail
