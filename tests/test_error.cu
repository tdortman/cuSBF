#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cusbf/error.hpp>

#include <memory>
#include <stdexcept>
#include <string>

namespace {

struct ScopeCounter {
    int* count;
    ~ScopeCounter() {
        ++(*count);
    }
};

__global__ void write_value_kernel(int* out, int value) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *out = value;
    }
}

template <typename Fn>
__global__ void apply_device_fn_kernel(int* out, Fn fn) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *out = fn(10);
    }
}

cusbf::Result<int> fallible_value(int x) {
    if (x < 0) {
        return cusbf::Err(cusbf::Error::invalid_argument("negative value"));
    }
    if (x == 99) {
        throw std::runtime_error("unexpected exception");
    }
    return x * 2;
}

cusbf::Result<void> fallible_void(int x) {
    if (x < 0) {
        return cusbf::Err(cusbf::Error::invalid_argument("negative void"));
    }
    if (x == 99) {
        throw std::runtime_error("unexpected void exception");
    }
    return cusbf::Ok();
}

cusbf::Result<std::unique_ptr<int>> fallible_unique(int x) {
    if (x < 0) {
        return cusbf::Err(cusbf::Error::invalid_argument("negative ptr"));
    }
    return std::make_unique<int>(x);
}

template <typename Fn>
cusbf::Result<int> launch_device_fn(int* d_out, Fn fn) {
    apply_device_fn_kernel<<<1, 1>>>(d_out, fn);
    CUSBF_CUDA_TRY(cudaGetLastError());
    CUSBF_CUDA_TRY(cudaDeviceSynchronize());
    int host_value = 0;
    CUSBF_CUDA_TRY(cudaMemcpy(&host_value, d_out, sizeof(int), cudaMemcpyDeviceToHost));
    return host_value;
}

cusbf::Result<int> run_try_inside_try_catch(int x, int& dtor_count) {
    try {
        ScopeCounter guard{&dtor_count};
        CUSBF_TRY(fallible_void(x));
        const int doubled = CUSBF_TRY(fallible_value(x));
        const auto ptr = CUSBF_TRY(fallible_unique(doubled));

        const cusbf::Result<int> lvalue_result = fallible_value(*ptr);
        const int quadrupled = CUSBF_TRY(lvalue_result);
        return quadrupled + 1;
    } catch (const std::runtime_error& e) {
        return cusbf::Err(cusbf::Error::io(e.what()));
    }
}

cusbf::Result<int> run_try_inside_catch_and_nested(int x, int fallback_arg) {
    try {
        try {
            return CUSBF_TRY(fallible_value(x));
        } catch (const std::runtime_error&) {
            return CUSBF_TRY(fallible_value(fallback_arg));
        }
    } catch (...) {
        return cusbf::Err(cusbf::Error::io("unknown"));
    }
}

cusbf::Result<int> run_try_with_extended_lambdas_in_try_catch() {
    int* d_out = nullptr;
    CUSBF_CUDA_TRY(cudaMalloc(&d_out, sizeof(int)));
    auto cleanup = [&]() {
        if (d_out != nullptr) {
            CUSBF_CUDA_ABORT(cudaFree(d_out));
            d_out = nullptr;
        }
    };

    try {
        const auto before =
            CUSBF_TRY(launch_device_fn(d_out, [] __device__(int v) { return v + 1; }));
        const auto after =
            CUSBF_TRY(launch_device_fn(d_out, [before] __device__(int v) { return v + before; }));
        write_value_kernel<<<1, 1>>>(d_out, after + 5);
        CUSBF_CUDA_TRY(cudaGetLastError());
        CUSBF_CUDA_TRY(cudaDeviceSynchronize());
        int final_value = 0;
        CUSBF_CUDA_TRY(cudaMemcpy(&final_value, d_out, sizeof(int), cudaMemcpyDeviceToHost));
        cleanup();
        return final_value;
    } catch (const std::exception& e) {
        cleanup();
        return cusbf::Err(cusbf::Error::io(e.what()));
    }
}

TEST(ResultMacrosTest, TryInsideTryCatchHandlesOkErrAndExceptions) {
    int dtors = 0;
    const auto ok = run_try_inside_try_catch(3, dtors);
    ASSERT_TRUE(ok.has_value());
    EXPECT_EQ(*ok, 13);
    EXPECT_EQ(dtors, 1);

    dtors = 0;
    const auto err = run_try_inside_try_catch(-1, dtors);
    ASSERT_FALSE(err.has_value());
    EXPECT_EQ(err.error().category(), cusbf::ErrorCategory::invalid_argument);
    EXPECT_EQ(dtors, 1);

    dtors = 0;
    const auto caught = run_try_inside_try_catch(99, dtors);
    ASSERT_FALSE(caught.has_value());
    EXPECT_EQ(caught.error().category(), cusbf::ErrorCategory::io);
    EXPECT_EQ(caught.error().message(), "unexpected void exception");
    EXPECT_EQ(dtors, 1);
}

TEST(ResultMacrosTest, TryInsideCatchBlockAndNestedTry) {
    const auto recovered = run_try_inside_catch_and_nested(99, 7);
    ASSERT_TRUE(recovered.has_value());
    EXPECT_EQ(*recovered, 14);

    const auto failed_recovery = run_try_inside_catch_and_nested(99, -2);
    ASSERT_FALSE(failed_recovery.has_value());
    EXPECT_EQ(failed_recovery.error().category(), cusbf::ErrorCategory::invalid_argument);
}

TEST(ResultMacrosTest, TryInsideTryCatchWithKernelsAndExtendedLambdas) {
    const auto result = run_try_with_extended_lambdas_in_try_catch();
    ASSERT_TRUE(result.has_value()) << result.error().message();
    // before = 10 + 1 = 11, after = 10 + 11 = 21, final = 21 + 5 = 26.
    EXPECT_EQ(*result, 26);
}

TEST(ResultMacrosTest, UnwrapWorksNestedAndInsideTryCatch) {
    try {
        CUSBF_UNWRAP(fallible_void(1));
        const int nested = CUSBF_UNWRAP(fallible_value(CUSBF_UNWRAP(fallible_value(4))));
        EXPECT_EQ(nested, 16);

        const cusbf::Result<int> lvalue = fallible_value(5);
        EXPECT_EQ(CUSBF_UNWRAP(lvalue), 10);

        const auto ptr = CUSBF_UNWRAP(fallible_unique(7));
        EXPECT_EQ(*ptr, 7);
    } catch (const std::exception& e) {
        FAIL() << "unexpected exception: " << e.what();
    }

    EXPECT_THROW((void)CUSBF_UNWRAP(fallible_value(-1)), std::runtime_error);
    EXPECT_THROW(CUSBF_UNWRAP(fallible_void(-1)), std::runtime_error);
}

}  // namespace
