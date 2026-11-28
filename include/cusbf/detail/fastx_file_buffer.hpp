#pragma once

#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <cusbf/error.hpp>

#if defined(__linux__)
    #include <fcntl.h>
    #include <sys/mman.h>
    #include <sys/stat.h>
    #include <unistd.h>
#endif

#include <cusbf/gzstreambuf.hpp>

#if defined(__has_include)
    #if __has_include(<libdeflate.h>)
        #include <libdeflate.h>
        #define CUSBF_HAS_LIBDEFLATE 1
    #endif
#endif
#ifndef CUSBF_HAS_LIBDEFLATE
    #define CUSBF_HAS_LIBDEFLATE 0
#endif

namespace cusbf::detail {

#if CUSBF_HAS_LIBDEFLATE
/// @brief Thread-local libdeflate decompressor handle (single-threaded per object).
struct LibdeflateDecompressorHandle {
    libdeflate_decompressor* handle{libdeflate_alloc_decompressor()};
    LibdeflateDecompressorHandle() = default;
    LibdeflateDecompressorHandle(const LibdeflateDecompressorHandle&) = delete;
    LibdeflateDecompressorHandle& operator=(const LibdeflateDecompressorHandle&) = delete;
    ~LibdeflateDecompressorHandle() {
        if (handle != nullptr) {
            libdeflate_free_decompressor(handle);
        }
    }
};

/// @brief Decodes one gzip member with libdeflate, validating header structure and ISIZE.
[[nodiscard]] inline libdeflate_result decompress_gzip_member_libdeflate(
    libdeflate_decompressor* decoder,
    std::string_view input,
    char* output,
    size_t capacity,
    size_t& consumed,
    size_t& produced
) {
    const auto byte = [&](size_t i) -> uint32_t {
        return static_cast<uint32_t>(static_cast<unsigned char>(input[i]));
    };
    if (input.size() < 18 || byte(0) != 0x1fu || byte(1) != 0x8bu || byte(2) != 8u ||
        (byte(3) & 0xe0u) != 0u) {
        return LIBDEFLATE_BAD_DATA;
    }
    const uint32_t flags = byte(3);
    const size_t end = input.size() - 8;
    size_t at = 10;
    if ((flags & 4u) != 0u) {
        if (end - at < 2) {
            return LIBDEFLATE_BAD_DATA;
        }
        const size_t length = byte(at) | (byte(at + 1) << 8);
        at += 2;
        if (length > end - at) {
            return LIBDEFLATE_BAD_DATA;
        }
        at += length;
    }
    for (const uint32_t flag : {8u, 16u}) {
        if ((flags & flag) != 0u) {
            const size_t terminator = input.find('\0', at);
            if (terminator == std::string_view::npos || terminator >= end) {
                return LIBDEFLATE_BAD_DATA;
            }
            at = terminator + 1;
        }
    }
    if ((flags & 2u) != 0u) {
        if (end - at < 2) {
            return LIBDEFLATE_BAD_DATA;
        }
        at += 2;
    }
    size_t deflate_bytes = 0;
    const auto status = libdeflate_deflate_decompress_ex(
        decoder, input.data() + at, end - at, output, capacity, &deflate_bytes, &produced
    );
    if (status != LIBDEFLATE_SUCCESS) {
        return status;
    }
    const size_t trailer = at + deflate_bytes;
    if (trailer + 8 > input.size()) {
        return LIBDEFLATE_BAD_DATA;
    }
    const uint32_t expected_size = byte(trailer + 4) | (byte(trailer + 5) << 8) |
                                   (byte(trailer + 6) << 16) | (byte(trailer + 7) << 24);
    if (static_cast<uint32_t>(produced) != expected_size) {
        return LIBDEFLATE_BAD_DATA;
    }
    consumed = trailer + 8;
    return LIBDEFLATE_SUCCESS;
}
#endif

/// @brief Read-only contiguous file payload for in-memory FASTX parsing.
class FastxFileBuffer {
   public:
    FastxFileBuffer() = default;
    FastxFileBuffer(const FastxFileBuffer&) = delete;
    FastxFileBuffer& operator=(const FastxFileBuffer&) = delete;
    FastxFileBuffer(FastxFileBuffer&& other) noexcept {
        *this = std::move(other);
    }

    FastxFileBuffer& operator=(FastxFileBuffer&& other) noexcept {
        if (this != &other) {
            release();
            owned_storage_ = std::move(other.owned_storage_);
            data_ = other.data_;
            size_ = other.size_;
#if defined(__linux__)
            mapped_ = other.mapped_;
            mapped_size_ = other.mapped_size_;
            other.mapped_ = nullptr;
            other.mapped_size_ = 0;
#endif
            other.data_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    ~FastxFileBuffer() {
        release();
    }

    /**
     * @brief Loads an uncompressed file via mmap (Linux) or read into memory.
     *
     * @param path Path to a non-gzip FASTA/FASTQ file.
     * @return Owning buffer with @ref data() spanning the full file.
     */
    [[nodiscard]] static Result<std::unique_ptr<FastxFileBuffer>> load(
        const std::filesystem::path& path
    ) {
        auto buffer = std::make_unique<FastxFileBuffer>();
        CUSBF_TRY(buffer->load_from_path(path));
        return buffer;
    }

#if CUSBF_HAS_LIBDEFLATE
    /**
     * @brief Loads and inflates a gzip FASTA/FASTQ file (single-member or BGZF) via libdeflate.
     *
     * @param path Path to a gzip-compressed FASTA/FASTQ file.
     * @return Owning buffer with @ref data() spanning the full inflated payload.
     */
    [[nodiscard]] static Result<std::unique_ptr<FastxFileBuffer>> load_gzip(
        const std::filesystem::path& path
    ) {
        auto compressed = CUSBF_TRY(load(path));
        auto inflated = std::make_unique<FastxFileBuffer>();
        CUSBF_TRY(inflated->inflate_gzip_view(compressed->data(), path));
        return inflated;
    }
#endif

    /// @brief Contiguous read-only file bytes.
    [[nodiscard]] std::string_view data() const noexcept {
        return std::string_view{data_, size_};
    }

    /// @brief True when the file is empty or load produced no bytes.
    [[nodiscard]] bool empty() const noexcept {
        return size_ == 0;
    }

   private:
    std::vector<char> owned_storage_;
    const char* data_{nullptr};
    size_t size_{0};

#if defined(__linux__)
    void* mapped_{nullptr};
    size_t mapped_size_{0};
#endif

    void release() {
#if defined(__linux__)
        if (mapped_ != nullptr) {
            munmap(mapped_, mapped_size_);
            mapped_ = nullptr;
            mapped_size_ = 0;
        }
#endif
        owned_storage_.clear();
        data_ = nullptr;
        size_ = 0;
    }

    [[nodiscard]] Result<void> load_from_path(const std::filesystem::path& path) {
        const std::string path_string = path.string();

#if defined(__linux__)
        const int fd = ::open(path_string.c_str(), O_RDONLY);
        if (fd == -1) {
            return Err(Error::io(std::format("Failed to open FASTA/FASTQ file: {}", path_string)));
        }

        struct stat file_status{};
        if (::fstat(fd, &file_status) != 0 || file_status.st_size < 0) {
            ::close(fd);
            return Err(Error::io(std::format("Failed to stat FASTA/FASTQ file: {}", path_string)));
        }

        if (file_status.st_size == 0) {
            ::close(fd);
            return {};
        }

        mapped_size_ = static_cast<size_t>(file_status.st_size);
        mapped_ = ::mmap(nullptr, mapped_size_, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (mapped_ == MAP_FAILED) {
            mapped_ = nullptr;
            mapped_size_ = 0;
            return Err(Error::io(std::format("Failed to mmap FASTA/FASTQ file: {}", path_string)));
        }

        data_ = static_cast<const char*>(mapped_);
        size_ = mapped_size_;
        return {};
#endif

        std::ifstream input(path_string, std::ios::binary);
        if (!input.is_open()) {
            return Err(Error::io(std::format("Failed to open FASTA/FASTQ file: {}", path_string)));
        }
        input.seekg(0, std::ios::end);
        const auto file_size = input.tellg();
        if (file_size < 0) {
            return Err(Error::io(std::format("Failed to size FASTA/FASTQ file: {}", path_string)));
        }
        owned_storage_.resize(static_cast<size_t>(file_size));
        input.seekg(0, std::ios::beg);
        if (!owned_storage_.empty()) {
            input.read(owned_storage_.data(), static_cast<std::streamsize>(owned_storage_.size()));
            if (!input) {
                return Err(
                    Error::io(std::format("Failed to read FASTA/FASTQ file: {}", path_string))
                );
            }
        }
        data_ = owned_storage_.data();
        size_ = owned_storage_.size();
        return {};
    }

#if CUSBF_HAS_LIBDEFLATE
    [[nodiscard]] Result<void>
    inflate_gzip_view(std::string_view input, const std::filesystem::path& path) {
        if (input.empty()) {
            return {};
        }
        static thread_local LibdeflateDecompressorHandle decoder;
        if (decoder.handle == nullptr) {
            return Err(Error::io("Failed to allocate libdeflate decompressor"));
        }
        // DNA FASTA/FASTQ compresses ~3-4x; check single-member ISIZE hint when reasonable.
        size_t guess = std::max<size_t>(input.size() * 4, size_t{1} << 16);
        if (input.size() >= 18) {
            const auto b = [&](size_t i) -> uint32_t {
                return static_cast<uint32_t>(static_cast<unsigned char>(input[i]));
            };
            const size_t n = input.size();
            const uint32_t isize = b(n - 4) | (b(n - 3) << 8) | (b(n - 2) << 16) | (b(n - 1) << 24);
            if (isize > input.size() && isize <= input.size() * 12) {
                guess = static_cast<size_t>(isize);
            }
        }
        owned_storage_.resize(guess);
        size_t consumed = 0;
        size_t produced = 0;
        while (consumed < input.size()) {
            size_t member_in = 0;
            size_t member_out = 0;
            const auto status = decompress_gzip_member_libdeflate(
                decoder.handle,
                input.substr(consumed),
                owned_storage_.data() + produced,
                owned_storage_.size() - produced,
                member_in,
                member_out
            );
            if (status == LIBDEFLATE_INSUFFICIENT_SPACE) {
                owned_storage_.resize(owned_storage_.size() * 2 + 1);
                continue;
            }
            if (status != LIBDEFLATE_SUCCESS) {
                return Err(
                    Error::io(
                        std::format("Failed to decompress gzip FASTX file: {}", path.string())
                    )
                );
            }
            consumed += member_in;
            produced += member_out;
        }
        owned_storage_.resize(produced);
        data_ = owned_storage_.data();
        size_ = owned_storage_.size();
        return {};
    }
#endif
};

/// @brief True when @p path is not gzip-compressed (mmap path is usable).
[[nodiscard]] inline bool fastx_file_supports_memory_map(const std::filesystem::path& path) {
    return !isGzipFile(path);
}

}  // namespace cusbf::detail
