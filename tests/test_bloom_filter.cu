#include <thrust/device_vector.h>
#include <array>
#include <random>
#include <string>

#include <cusbf/dense_packed.hpp>
#include <cusbf/device_span.cuh>

#include "test_support.cuh"

TEST_F(BloomFilterTest, InsertAndQuerySameSequenceHasNoFalseNegatives) {
    cusbf::filter<TestConfig> filter(1 << 12);

    const std::string sequence = "ACGTACGTACGTACGT";
    const uint64_t inserted = CUSBF_UNWRAP(filter.insert_sequence(sequence));
    const auto hits = CUSBF_UNWRAP(filter.contains_sequence(sequence));

    ASSERT_EQ(inserted, sequence.size() - TestConfig::k + 1);
    ASSERT_EQ(hits.size(), inserted);
    EXPECT_TRUE(allOnes(hits));
}

TEST_F(BloomFilterTest, DensePackedMatchesByteSequenceInsertAndQuery) {
    cusbf::filter<TestConfig> filter(1 << 12);

    const std::string sequence = "ACGTACGTACGTACGTACGTACGT";
    const std::vector<uint64_t> packed = cusbf::pack_dense_sequence<TestConfig>(sequence);
    const uint64_t num_symbols = sequence.size();

    const uint64_t inserted = CUSBF_UNWRAP(filter.insert_dense_packed(packed, num_symbols));
    const auto hits = CUSBF_UNWRAP(filter.contains_dense_packed(packed, num_symbols));

    ASSERT_EQ(inserted, num_symbols - TestConfig::k + 1);
    ASSERT_EQ(hits.size(), inserted);
    EXPECT_TRUE(allOnes(hits));

    const auto byteHits = CUSBF_UNWRAP(filter.contains_sequence(sequence));
    EXPECT_EQ(hits, byteHits);
}

TEST_F(BloomFilterTest, DensePackedDeviceAsyncMatchesHostPath) {
    cusbf::filter<TestConfig> filter(1 << 12);

    const std::string sequence = "ACGTACGTACGTACGT";
    const std::vector<uint64_t> packed = cusbf::pack_dense_sequence<TestConfig>(sequence);
    thrust::device_vector<uint64_t> d_packed(packed.begin(), packed.end());

    const uint64_t inserted = CUSBF_UNWRAP(filter.insert_dense_packed_async(
        cusbf::device_span<const uint64_t>{
            thrust::raw_pointer_cast(d_packed.data()), d_packed.size()
        },
        sequence.size()
    ));
    ASSERT_EQ(inserted, sequence.size() - TestConfig::k + 1);
    CUSBF_CUDA_CALL(cudaDeviceSynchronize());

    thrust::device_vector<uint8_t> d_output(inserted);
    cusbf::require_void(filter.contains_dense_packed_async(
        cusbf::device_span<const uint64_t>{
            thrust::raw_pointer_cast(d_packed.data()), d_packed.size()
        },
        sequence.size(),
        cusbf::device_span<uint8_t>{thrust::raw_pointer_cast(d_output.data()), d_output.size()}
    ));
    CUSBF_CUDA_CALL(cudaDeviceSynchronize());

    std::vector<uint8_t> hits(inserted);
    CUSBF_CUDA_CALL(cudaMemcpy(
        hits.data(), thrust::raw_pointer_cast(d_output.data()), hits.size(), cudaMemcpyDeviceToHost
    ));
    EXPECT_TRUE(allOnes(hits));
}

TEST_F(BloomFilterTest, DensePackedProteinMatchesByteSequenceInsertAndQuery) {
    cusbf::filter<ProteinTestConfig> filter(1 << 14);

    const std::string sequence = "ACDEFGHIKLMNPQRSTVWYACDEF";
    const std::vector<uint64_t> packed = cusbf::pack_dense_sequence<ProteinTestConfig>(sequence);
    const uint64_t num_symbols = sequence.size();

    const uint64_t inserted = CUSBF_UNWRAP(filter.insert_dense_packed(packed, num_symbols));
    const auto hits = CUSBF_UNWRAP(filter.contains_dense_packed(packed, num_symbols));

    ASSERT_EQ(inserted, num_symbols - ProteinTestConfig::k + 1);
    ASSERT_EQ(hits.size(), inserted);
    EXPECT_TRUE(allOnes(hits));

    const auto byteHits = CUSBF_UNWRAP(filter.contains_sequence(sequence));
    EXPECT_EQ(hits, byteHits);
}

TEST_F(BloomFilterTest, InvalidBasesResetForwardWindows) {
    cusbf::filter<TestConfig> filter(1 << 12);

    const std::string sequence = "ACGTNACGTACGTA";
    const auto inserted = CUSBF_UNWRAP(filter.insert_sequence(sequence));
    const auto hits = CUSBF_UNWRAP(filter.contains_sequence(sequence));

    EXPECT_EQ(inserted, hits.size());
    const std::vector<uint8_t> expected = {0, 0, 0, 0, 0, 1, 1, 1, 1, 1};
    EXPECT_EQ(hits, expected);
}

TEST_F(BloomFilterTest, RepeatedInsertionIsIdempotent) {
    cusbf::filter<TestConfig> filter(1 << 12);

    const std::string sequence = "ACGTACGTACGTACGT";
    const auto firstInserted = CUSBF_UNWRAP(filter.insert_sequence(sequence));
    const float firstLoadFactor = filter.load_factor();

    const auto secondInserted = CUSBF_UNWRAP(filter.insert_sequence(sequence));
    const float secondLoadFactor = filter.load_factor();

    EXPECT_EQ(firstInserted, secondInserted);
    EXPECT_FLOAT_EQ(firstLoadFactor, secondLoadFactor);
}

TEST_F(BloomFilterTest, ShortSequenceInsertAndQueryReturnEmpty) {
    cusbf::filter<TestConfig> filter(1 << 12);

    const std::string shortSequence = "ACGT";
    const uint64_t inserted = CUSBF_UNWRAP(filter.insert_sequence(shortSequence));
    const auto hits = CUSBF_UNWRAP(filter.contains_sequence(shortSequence));

    EXPECT_EQ(inserted, 0);
    EXPECT_TRUE(hits.empty());
}

TEST_F(BloomFilterTest, ShortSequenceDeviceOutputBufferRemainsUnchanged) {
    cusbf::filter<TestConfig> filter(1 << 12);

    thrust::device_vector<char> d_sequence({'A', 'C', 'G', 'T'});
    thrust::device_vector<uint8_t> d_output(1, uint8_t{0xAB});

    cusbf::require_void(filter.contains_sequence_async(
        cusbf::device_span<const char>{
            thrust::raw_pointer_cast(d_sequence.data()), d_sequence.size()
        },
        cusbf::device_span<uint8_t>{thrust::raw_pointer_cast(d_output.data()), d_output.size()}
    ));

    uint8_t after = 0;
    ASSERT_EQ(
        cudaMemcpy(
            &after,
            thrust::raw_pointer_cast(d_output.data()),
            sizeof(uint8_t),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    EXPECT_EQ(after, uint8_t{0xAB});
}

TEST_F(BloomFilterTest, ClearResetsMembership) {
    cusbf::filter<TestConfig> filter(1 << 12);

    const std::string sequence = "ACGTACGTACGTACGT";
    (void)CUSBF_UNWRAP(filter.insert_sequence(sequence));
    (void)CUSBF_UNWRAP(filter.clear());

    const auto hits = CUSBF_UNWRAP(filter.contains_sequence(sequence));
    EXPECT_TRUE(std::all_of(hits.begin(), hits.end(), [](uint8_t value) { return value == 0; }));
}

TEST_F(BloomFilterTest, DeviceOutputMatchesHostContainsResults) {
    cusbf::filter<TestConfig> filter(1 << 13);

    const std::string insertedSequence = "ACGTACGTACGTACGTACGTACGT";
    const std::string querySequence = "TACGTACGTACGTACGTACGTACG";
    (void)CUSBF_UNWRAP(filter.insert_sequence(insertedSequence));

    const auto hostHits = CUSBF_UNWRAP(filter.contains_sequence(querySequence));
    ASSERT_FALSE(hostHits.empty());

    thrust::device_vector<char> d_query(querySequence.begin(), querySequence.end());
    thrust::device_vector<uint8_t> d_output(hostHits.size());

    cusbf::require_void(filter.contains_sequence_async(
        cusbf::device_span<const char>{thrust::raw_pointer_cast(d_query.data()), d_query.size()},
        cusbf::device_span<uint8_t>{thrust::raw_pointer_cast(d_output.data()), d_output.size()}
    ));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<uint8_t> deviceHits(hostHits.size());
    thrust::copy(d_output.begin(), d_output.end(), deviceHits.begin());

    EXPECT_EQ(deviceHits, hostHits);
}

TEST_F(BloomFilterTest, HostSequenceDeviceOutputMatchesHostContainsResults) {
    cusbf::filter<TestConfig> filter(1 << 13);

    const std::string insertedSequence = "ACGTACGTACGTACGTACGTACGT";
    const std::string querySequence = "TACGTACGTACGTACGTACGTACG";
    (void)CUSBF_UNWRAP(filter.insert_sequence(insertedSequence));

    const auto hostHits = CUSBF_UNWRAP(filter.contains_sequence(querySequence));
    ASSERT_FALSE(hostHits.empty());

    thrust::device_vector<uint8_t> d_output(hostHits.size());
    cusbf::require_void(filter.contains_sequence(
        querySequence,
        cusbf::device_span<uint8_t>{thrust::raw_pointer_cast(d_output.data()), d_output.size()}
    ));

    std::vector<uint8_t> deviceHits(hostHits.size());
    thrust::copy(d_output.begin(), d_output.end(), deviceHits.begin());

    EXPECT_EQ(deviceHits, hostHits);
}

TEST_F(BloomFilterTest, MultipleInsertionsRemainQueryable) {
    cusbf::filter<TestConfig> filter(1 << 14);

    const std::string sequenceA = "ACGTACGTACGTACGT";
    const std::string sequenceB = "TGCATGCATGCATGCA";

    (void)CUSBF_UNWRAP(filter.insert_sequence(sequenceA));
    (void)CUSBF_UNWRAP(filter.insert_sequence(sequenceB));

    const auto hitsA = CUSBF_UNWRAP(filter.contains_sequence(sequenceA));
    const auto hitsB = CUSBF_UNWRAP(filter.contains_sequence(sequenceB));

    EXPECT_TRUE(allOnes(hitsA));
    EXPECT_TRUE(allOnes(hitsB));
}

TEST_F(BloomFilterTest, LowercaseInsertionMatchesUppercaseQuery) {
    cusbf::filter<TestConfig> filter(1 << 12);

    const std::string lowerSequence = "acgtacgtacgtacgt";
    const std::string upperSequence = "ACGTACGTACGTACGT";

    (void)CUSBF_UNWRAP(filter.insert_sequence(lowerSequence));

    const auto upperHits = CUSBF_UNWRAP(filter.contains_sequence(upperSequence));
    const auto lowerHits = CUSBF_UNWRAP(filter.contains_sequence(lowerSequence));

    EXPECT_TRUE(allOnes(upperHits));
    EXPECT_TRUE(allOnes(lowerHits));
}

TEST_F(BloomFilterTest, ProteinAlphabetInsertAndQuerySameSequenceHasNoFalseNegatives) {
    cusbf::filter<ProteinTestConfig> filter(1 << 12);

    const std::string sequence = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    const uint64_t inserted = CUSBF_UNWRAP(filter.insert_sequence(sequence));
    const auto hits = CUSBF_UNWRAP(filter.contains_sequence(sequence));

    ASSERT_EQ(inserted, sequence.size() - ProteinTestConfig::k + 1);
    ASSERT_EQ(hits.size(), inserted);
    EXPECT_TRUE(allOnes(hits));
}

TEST_F(BloomFilterTest, ProteinAlphabetLowercaseMatchesUppercaseQuery) {
    cusbf::filter<ProteinTestConfig> filter(1 << 12);

    const std::string lowerSequence = "abcdefghijklmnopqrstuvwxyz";
    const std::string upperSequence = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";

    (void)CUSBF_UNWRAP(filter.insert_sequence(lowerSequence));

    EXPECT_TRUE(allOnes(CUSBF_UNWRAP(filter.contains_sequence(upperSequence))));
    EXPECT_TRUE(allOnes(CUSBF_UNWRAP(filter.contains_sequence(lowerSequence))));
}

TEST_F(BloomFilterTest, ProteinAlphabetInvalidSymbolsResetForwardWindows) {
    cusbf::filter<ProteinTestConfig> filter(1 << 12);

    const std::string sequence = "ACDE*ACDEFGHI";
    const auto inserted = CUSBF_UNWRAP(filter.insert_sequence(sequence));
    const auto hits = CUSBF_UNWRAP(filter.contains_sequence(sequence));

    EXPECT_EQ(inserted, hits.size());
    const std::vector<uint8_t> expected = {0, 0, 0, 0, 0, 1, 1, 1, 1};
    EXPECT_EQ(hits, expected);
}

TEST_F(BloomFilterTest, CustomAlphabetUsesExplicitInvalidSentinel) {
    cusbf::filter<CustomAlphabetTestConfig> filter(1 << 12);

    const std::string sequence = "xyz!xyz";
    const auto inserted = CUSBF_UNWRAP(filter.insert_sequence(sequence));
    const auto hits = CUSBF_UNWRAP(filter.contains_sequence(sequence));

    EXPECT_EQ(inserted, hits.size());
    const std::vector<uint8_t> expected = {1, 0, 0, 0, 1};
    EXPECT_EQ(hits, expected);
}

TEST_F(BloomFilterTest, DnaTripletAlphabetInsertAndQuerySameSequenceHasNoFalseNegatives) {
    cusbf::filter<TripletTestConfig> filter(1 << 12);

    const std::string sequence = "ACGTACGTTAAACCCGGGTTT";
    const uint64_t inserted = CUSBF_UNWRAP(filter.insert_sequence(sequence));
    const auto hits = CUSBF_UNWRAP(filter.contains_sequence(sequence));

    ASSERT_EQ(
        inserted, sequence.size() / TripletTestConfig::symbolWidth - TripletTestConfig::k + 1
    );
    ASSERT_EQ(hits.size(), inserted);
    EXPECT_TRUE(allOnes(hits));
}

TEST_F(BloomFilterTest, DnaTripletAlphabetLowercaseMatchesUppercaseQuery) {
    cusbf::filter<TripletTestConfig> filter(1 << 12);

    const std::string lowerSequence = "acgtacgttaaacccgggttt";
    const std::string upperSequence = "ACGTACGTTAAACCCGGGTTT";

    (void)CUSBF_UNWRAP(filter.insert_sequence(lowerSequence));

    EXPECT_TRUE(allOnes(CUSBF_UNWRAP(filter.contains_sequence(upperSequence))));
    EXPECT_TRUE(allOnes(CUSBF_UNWRAP(filter.contains_sequence(lowerSequence))));
}

TEST_F(BloomFilterTest, DnaTripletAlphabetInvalidTripletsResetForwardWindows) {
    cusbf::filter<TripletTestConfig> filter(1 << 12);

    const std::string sequence = "ACGTACNNNGGGTTTAAA";
    const auto inserted = CUSBF_UNWRAP(filter.insert_sequence(sequence));
    const auto hits = CUSBF_UNWRAP(filter.contains_sequence(sequence));

    EXPECT_EQ(inserted, hits.size());
    const std::vector<uint8_t> expected = {0, 0, 0, 1};
    EXPECT_EQ(hits, expected);
}

TEST_F(BloomFilterTest, DnaTripletAlphabetIgnoresTrailingIncompleteTriplet) {
    cusbf::filter<TripletTestConfig> filter(1 << 12);

    const std::string sequence = "ACGTACGTTAAACCCGGGTTTAA";
    const auto inserted = CUSBF_UNWRAP(filter.insert_sequence(sequence));
    const auto hits = CUSBF_UNWRAP(filter.contains_sequence(sequence));

    EXPECT_EQ(inserted, 5u);
    EXPECT_EQ(hits.size(), 5u);
    EXPECT_TRUE(allOnes(hits));
}

TEST_F(BloomFilterTest, DeviceRecordBatchInsertMatchesHostSequencePath) {
    cusbf::filter<TestConfig> filter(1 << 14);

    const std::string record1 = "ACGTACGTACGT";
    const std::string record2 = "TTGGAACCTTGG";
    const char separator = static_cast<char>(TestConfig::Alphabet::separator);
    const std::string device_sequence = record1 + separator + record2;

    thrust::device_vector<char> d_seq(device_sequence.begin(), device_sequence.end());
    const cusbf::device_span<const char> d_span{
        thrust::raw_pointer_cast(d_seq.data()), d_seq.size()
    };

    const std::array<cusbf::RecordRange, 2> ranges{
        {{0, static_cast<uint64_t>(record1.size())},
         {static_cast<uint64_t>(record1.size() + 1), static_cast<uint64_t>(record2.size())}}
    };

    const uint64_t inserted = CUSBF_UNWRAP(filter.insert_record_batch_async(d_span, ranges));
    // 12 bases each = 12 symbols, k=5 → 8 kmers each → 16 total
    ASSERT_EQ(inserted, 16);
    CUSBF_CUDA_CALL(cudaDeviceSynchronize());

    const auto hits1 = CUSBF_UNWRAP(filter.contains_sequence(record1));
    ASSERT_EQ(hits1.size(), 8);
    EXPECT_TRUE(allOnes(hits1));

    const auto hits2 = CUSBF_UNWRAP(filter.contains_sequence(record2));
    ASSERT_EQ(hits2.size(), 8);
    EXPECT_TRUE(allOnes(hits2));
}

TEST_F(BloomFilterTest, DeviceRecordBatchQueryMatchesHostContains) {
    cusbf::filter<TestConfig> filter(1 << 14);

    const std::string record1 = "ACGTACGTACGT";
    const std::string record2 = "TTGGAACCTTGG";
    CUSBF_UNWRAP(filter.insert_sequence(record1));
    CUSBF_UNWRAP(filter.insert_sequence(record2));

    const char separator = static_cast<char>(TestConfig::Alphabet::separator);
    const std::string query_seq = record1 + separator + record2;

    thrust::device_vector<char> d_seq(query_seq.begin(), query_seq.end());
    const cusbf::device_span<const char> d_span{
        thrust::raw_pointer_cast(d_seq.data()), d_seq.size()
    };

    const std::array<cusbf::RecordRange, 2> ranges{
        {{0, static_cast<uint64_t>(record1.size())},
         {static_cast<uint64_t>(record1.size() + 1), static_cast<uint64_t>(record2.size())}}
    };

    // Full span: 25 bytes → 21 k-mer windows (k=5). Separator spans 5 windows.
    const uint64_t totalKmers = 21;
    thrust::device_vector<uint8_t> d_output(totalKmers);

    cusbf::require_void(filter.contains_record_batch_async(
        d_span,
        ranges,
        cusbf::device_span<uint8_t>{thrust::raw_pointer_cast(d_output.data()), d_output.size()}
    ));
    CUSBF_CUDA_CALL(cudaDeviceSynchronize());

    std::vector<uint8_t> hits(totalKmers);
    CUSBF_CUDA_CALL(cudaMemcpy(
        hits.data(), thrust::raw_pointer_cast(d_output.data()), hits.size(), cudaMemcpyDeviceToHost
    ));

    // First 8 k-mers from record1: all present.
    for (size_t i = 0; i < 8; ++i) {
        EXPECT_EQ(hits[i], 1) << "record 1 k-mer " << i;
    }
    // Middle 5 k-mers span the 'N' separator: all absent (invalid symbol).
    for (size_t i = 8; i < 13; ++i) {
        EXPECT_EQ(hits[i], 0) << "separator k-mer " << i;
    }
    // Last 8 k-mers from record2: all present.
    for (size_t i = 13; i < 21; ++i) {
        EXPECT_EQ(hits[i], 1) << "record 2 k-mer " << i;
    }
}

namespace {

using PaperConfig = cusbf::Config<31, 28, 16, 4>;

std::string randomDna(uint64_t length, uint64_t seed, uint64_t invalid_every) {
    constexpr std::array<char, 4> bases{'A', 'C', 'G', 'T'};
    std::mt19937_64 rng(seed);
    std::string sequence(length, 'A');
    for (char& base : sequence) {
        const uint64_t r = rng();
        base = invalid_every != 0 && r % invalid_every == 0 ? 'N' : bases[r >> 62];
    }
    return sequence;
}

/// Smallest filter that takes the region-grouped insert path: eight times the L2 size.
uint64_t regionInsertFilterBits() {
    int device = 0;
    int l2_bytes = 0;
    CUSBF_CUDA_CALL(cudaGetDevice(&device));
    CUSBF_CUDA_CALL(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, device));
    return cuda::std::bit_ceil(uint64_t{8} * 8 * static_cast<uint64_t>(l2_bytes));
}

}  // namespace

// Seven k-mers per shard in one batch take the region path in two chunks with a ragged
// tail. Slices of one k-mer per shard stay on the direct path.
TEST_F(BloomFilterTest, RegionGroupedInsertMatchesDirectInsert) {
    const uint64_t filter_bits = regionInsertFilterBits();
    const uint64_t shards = filter_bits / PaperConfig::filterBlockBits;
    const uint64_t num_kmers = 7 * shards + 12345;
    const std::string sequence = randomDna(num_kmers + PaperConfig::k - 1, 1, 1000);
    const std::string negatives = randomDna(uint64_t{1} << 20, 2, 0);
    const thrust::device_vector<char> d_sequence(sequence.begin(), sequence.end());
    const char* d_bases = thrust::raw_pointer_cast(d_sequence.data());

    cusbf::filter<PaperConfig> grouped(filter_bits);
    (void)CUSBF_UNWRAP(
        grouped.insert_sequence_async(cusbf::device_span<const char>{d_bases, sequence.size()})
    );

    cusbf::filter<PaperConfig> direct(filter_bits);
    for (uint64_t first = 0; first < num_kmers; first += shards) {
        const uint64_t kmers = std::min(shards, num_kmers - first);
        (void)CUSBF_UNWRAP(direct.insert_sequence_async(
            cusbf::device_span<const char>{d_bases + first, kmers + PaperConfig::k - 1}
        ));
    }
    CUSBF_CUDA_CALL(cudaDeviceSynchronize());

    EXPECT_EQ(grouped.load_factor(), direct.load_factor());
    EXPECT_EQ(
        CUSBF_UNWRAP(grouped.contains_sequence(negatives)),
        CUSBF_UNWRAP(direct.contains_sequence(negatives))
    );

    const auto hits = CUSBF_UNWRAP(grouped.contains_sequence(sequence));
    ASSERT_EQ(hits.size(), num_kmers);
    uint64_t next_valid_start = 0;
    uint64_t false_negatives = 0;
    for (uint64_t i = 0; i < sequence.size(); ++i) {
        if (sequence[i] == 'N') {
            next_valid_start = i + 1;
        } else if (i + 1 >= next_valid_start + PaperConfig::k) {
            false_negatives += hits[i + 1 - PaperConfig::k] == 0;
        }
    }
    EXPECT_EQ(false_negatives, 0);
}

// Region chunks start at dense-packed word boundaries, compare against the byte path.
TEST_F(BloomFilterTest, RegionGroupedDensePackedInsertMatchesByteSequenceInsert) {
    const uint64_t filter_bits = regionInsertFilterBits();
    const uint64_t shards = filter_bits / PaperConfig::filterBlockBits;
    const uint64_t num_kmers = 7 * shards + 12345;
    const std::string sequence = randomDna(num_kmers + PaperConfig::k - 1, 3, 0);
    const std::string negatives = randomDna(uint64_t{1} << 20, 4, 0);
    const std::vector<uint64_t> packed = cusbf::pack_dense_sequence<PaperConfig>(sequence);

    cusbf::filter<PaperConfig> dense(filter_bits);
    (void)CUSBF_UNWRAP(dense.insert_dense_packed(packed, sequence.size()));
    cusbf::filter<PaperConfig> bytes(filter_bits);
    (void)CUSBF_UNWRAP(bytes.insert_sequence(sequence));

    EXPECT_EQ(dense.load_factor(), bytes.load_factor());
    EXPECT_EQ(
        CUSBF_UNWRAP(dense.contains_sequence(negatives)),
        CUSBF_UNWRAP(bytes.contains_sequence(negatives))
    );
    EXPECT_TRUE(allOnes(CUSBF_UNWRAP(dense.contains_sequence(sequence))));
}
