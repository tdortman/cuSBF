#pragma once

#include <cuda_runtime.h>
#include <cuda/std/expected>

#include <cstdint>
#include <cstdio>
#include <format>
#include <source_location>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

namespace cusbf {

/// @brief File, line, and column for a C++ call site or FASTX input position.
struct SourceLocation {
    std::string file;
    uint32_t line{};
    uint32_t column{};

    [[nodiscard]] static SourceLocation from(std::source_location location) {
        return SourceLocation{
            location.file_name(),
            static_cast<uint32_t>(location.line()),
            static_cast<uint32_t>(location.column()),
        };
    }

    [[nodiscard]] static SourceLocation
    fastx(std::string_view file, uint32_t line, uint32_t column) {
        return SourceLocation{std::string(file), line, column};
    }

    [[nodiscard]] std::string to_string() const {
        return std::format("{}:{}:{}", file, line, column);
    }
};

struct CudaError {
    cudaError_t code{};
    SourceLocation location;
    std::string message;
};

struct IoError {
    std::string message;
};

struct FastxParseError {
    SourceLocation location;
    std::string message;
};

struct InvalidArgumentError {
    std::string message;
};

struct ResourceError {
    std::string message;
};

/// @brief Error category for @ref Result failures.
enum class ErrorCategory : uint8_t {
    cuda,
    io,
    fastx_parse,
    invalid_argument,
    resource,
};

/// @brief Error payload carried in @ref Result on failure.
struct Error {
    std::variant<CudaError, IoError, FastxParseError, InvalidArgumentError, ResourceError> kind;

    [[nodiscard]] ErrorCategory category() const noexcept {
        return static_cast<ErrorCategory>(kind.index());
    }

    [[nodiscard]] const std::string& message() const noexcept {
        return std::visit(
            [](const auto& error) -> const std::string& { return error.message; }, kind
        );
    }

    [[nodiscard]] const CudaError* as_cuda() const noexcept {
        return std::get_if<CudaError>(&kind);
    }

    [[nodiscard]] const IoError* as_io() const noexcept {
        return std::get_if<IoError>(&kind);
    }

    [[nodiscard]] const FastxParseError* as_fastx_parse() const noexcept {
        return std::get_if<FastxParseError>(&kind);
    }

    [[nodiscard]] const InvalidArgumentError* as_invalid_argument() const noexcept {
        return std::get_if<InvalidArgumentError>(&kind);
    }

    [[nodiscard]] const ResourceError* as_resource() const noexcept {
        return std::get_if<ResourceError>(&kind);
    }

    [[nodiscard]] static Error
    cuda(cudaError_t code, std::source_location location = std::source_location::current()) {
        const SourceLocation site = SourceLocation::from(location);
        return Error{CudaError{
            code,
            site,
            std::format("{}: {}", site.to_string(), cudaGetErrorString(code)),
        }};
    }

    [[nodiscard]] static Error io(std::string message) {
        return Error{IoError{std::move(message)}};
    }

    [[nodiscard]] static Error fastx_parse(SourceLocation site, std::string_view detail) {
        const std::string location_text = site.to_string();
        return Error{FastxParseError{
            std::move(site),
            std::format("{}: {}", location_text, detail),
        }};
    }

    [[nodiscard]] static Error invalid_argument(std::string message) {
        return Error{InvalidArgumentError{std::move(message)}};
    }

    [[nodiscard]] static Error resource(std::string message) {
        return Error{ResourceError{std::move(message)}};
    }
};
static_assert(static_cast<size_t>(ErrorCategory::cuda) == 0);
static_assert(static_cast<size_t>(ErrorCategory::io) == 1);
static_assert(static_cast<size_t>(ErrorCategory::fastx_parse) == 2);
static_assert(static_cast<size_t>(ErrorCategory::invalid_argument) == 3);
static_assert(static_cast<size_t>(ErrorCategory::resource) == 4);

/**
 * @brief Fallible API result: @c cuda::std::expected<T, Error> with cuSBF factories.
 *
 * Layout-compatible with the base type. Inherits construction, @c operator*, @c operator->,
 * @c value, @c error, and conversion from @c cuda::std::unexpected<Error>.
 */
template <typename T>
struct [[nodiscard]] Result : cuda::std::expected<T, Error> {
    using cuda::std::expected<T, Error>::expected;

    [[nodiscard]] static Result ok(T value) {
        return Result(std::move(value));
    }

    [[nodiscard]] static Result err(Error error) {
        return Result(cuda::std::unexpect, std::move(error));
    }
};

template <>
struct [[nodiscard]] Result<void> : cuda::std::expected<void, Error> {
    using cuda::std::expected<void, Error>::expected;

    [[nodiscard]] static Result ok() {
        return {};
    }

    [[nodiscard]] static Result err(Error error) {
        return Result(cuda::std::unexpect, std::move(error));
    }
};

/// @brief Aborts when a @ref Result is unsuccessful (benchmarks and tests).
inline void require_void(const Result<void>& result) {
    if (!result) {
        std::fputs(result.error().message().c_str(), stderr);
        std::fputc('\n', stderr);
        std::abort();
    }
}

/// @brief Terminates the process when @p error is not @c cudaSuccess (for RAII teardown only).
inline void cuda_abort_on_error(
    cudaError_t error,
    std::source_location location = std::source_location::current()
) {
    if (error == cudaSuccess) {
        return;
    }
    const Error err = Error::cuda(error, location);
    std::fputs(err.message().c_str(), stderr);
    std::fputc('\n', stderr);
    std::abort();
}

namespace detail {

// Host-only unwrap helpers. Used both as the success path of CUSBF_TRY and directly as the
// parse-only expansion of CUSBF_TRY during NVCC's cicc device pass (which parses host code for
// type-checking and kernel/lambda discovery without emitting it).
template <typename T>
    requires(!std::is_void_v<T>)
inline T try_unwrap_success(Result<T>&& result) {
    return std::move(*result);
}

template <typename T>
    requires(!std::is_void_v<T>)
inline T try_unwrap_success(const Result<T>& result) {
    return *result;
}

inline void try_unwrap_success(const Result<void>& result) {
    (void)result;
}

template <typename T>
    requires(!std::is_void_v<T>)
inline T unwrap_result(Result<T>&& result) {
    if (!result) {
        throw std::runtime_error(result.error().message());
    }
    return std::move(*result);
}

template <typename T>
    requires(!std::is_void_v<T>)
inline T unwrap_result(const Result<T>& result) {
    if (!result) {
        throw std::runtime_error(result.error().message());
    }
    return *result;
}

inline void unwrap_result(const Result<void>& result) {
    if (!result) {
        throw std::runtime_error(result.error().message());
    }
}

/// Copies @p error for propagation (avoids moving out of @c expected::error()).
[[nodiscard]] inline cuda::std::unexpected<Error> propagate_error(const Error& error) {
    return cuda::std::unexpected<Error>(Error{error});
}

}  // namespace detail

/// @brief Failure return; converts to any @c Result<T> via @c cuda::std::unexpected.
[[nodiscard]] inline cuda::std::unexpected<Error> Err(Error error) {
    return cuda::std::unexpected<Error>(std::move(error));
}

/// @brief Success return for @c Result<void>; same as @c return {}.
[[nodiscard]] inline Result<void> Ok() noexcept {
    return Result<void>::ok();
}

/// @brief Checks a CUDA runtime call and returns an error on failure.
[[nodiscard]] inline Result<void>
cuda_try(cudaError_t error, std::source_location location = std::source_location::current()) {
    if (error == cudaSuccess) {
        return Ok();
    }
    return Err(Error::cuda(error, location));
}

}  // namespace cusbf

/// @brief Propagates a @ref cusbf::Result failure from the enclosing host function.
///
/// On failure, copies the error then returns @c cuda::std::unexpected<Error> (does not move out of
/// the source @c expected). On success, yields the value for valued results, or nothing for
/// @c Result<void>. Usable as a statement (@c CUSBF_TRY(expr);) or in initializers
/// (@c auto x = CUSBF_TRY(expr);).
///
/// Uses a GNU statement expression on host compilation passes and a host-only parse stub during
/// NVCC's @c cicc device pass so @c CUSBF_TRY works inside @c try/catch blocks without an IIFE.
#if defined(__NVCC__) && defined(__CUDA_ARCH__)
    #define CUSBF_TRY(expr) ::cusbf::detail::try_unwrap_success((expr))
#else
    #define CUSBF_TRY(expr)                                                     \
        ({                                                                      \
            auto&& _cusbf_result = (expr);                                      \
            if (!_cusbf_result) {                                               \
                return ::cusbf::detail::propagate_error(_cusbf_result.error()); \
            }                                                                   \
            ::cusbf::detail::try_unwrap_success(                                \
                std::forward<decltype(_cusbf_result)>(_cusbf_result)            \
            );                                                                  \
        })
#endif

/// @brief Unwraps a @ref cusbf::Result or throws @c std::runtime_error on failure (tests and apps).
#define CUSBF_UNWRAP(expr) ::cusbf::detail::unwrap_result((expr))

/// @brief Checks a CUDA call and aborts on failure (destructors and RAII only).
#define CUSBF_CUDA_ABORT(expr) ::cusbf::cuda_abort_on_error((expr))

/// @brief Propagates a CUDA error wrapped in @ref cusbf::Result<void>.
#define CUSBF_CUDA_TRY(expr) CUSBF_TRY(::cusbf::cuda_try((expr)))
