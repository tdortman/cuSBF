#include <thrust/device_vector.h>
#include <array>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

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

}  // namespace

// Every m-mer of a two-letter sequence leaves half of its low bits zero, so shard
// selection must not depend on the low bits of the m-mer alone.
TEST_F(BloomFilterTest, LowComplexitySequenceSpreadsOverShards) {
    using Config = cusbf::Config<31, 28, 21, 4>;
    const auto two_letter_dna = [](uint64_t length, uint64_t seed) {
        std::mt19937_64 rng(seed);
        std::string sequence(length, 'A');
        for (char& base : sequence) {
            base = (rng() >> 63) != 0 ? 'C' : 'A';
        }
        return sequence;
    };

    // About 21 bits per k-mer, and 2^31 possible k-mers make true hits negligible.
    cusbf::filter<Config> filter(uint64_t{1} << 22);
    (void)CUSBF_UNWRAP(filter.insert_sequence(two_letter_dna(200'000, 1)));
    const auto hits = CUSBF_UNWRAP(filter.contains_sequence(two_letter_dna(1'000'000, 2)));

    const auto positives = static_cast<uint64_t>(std::count(hits.begin(), hits.end(), uint8_t{1}));
    EXPECT_LT(positives * 100, hits.size());
}

// Diverged copies of one repeat keep its minimizers but hold different k-mers, far more
// than the shards of those minimizers can tell apart. Full shards must pass later copies
// on, and every copy must stay found while shards fill up between inserts.
TEST_F(BloomFilterTest, RepeatFamilySpillsFromFullShards) {
    using Config = cusbf::Config<31, 28, 16, 4>;
    constexpr uint64_t copy_length = 200;
    constexpr uint64_t inserted_copies = 1000;
    constexpr uint64_t queried_copies = 1000;
    const std::string consensus = randomDna(copy_length, 5, 0);
    std::mt19937_64 rng(6);
    const auto diverged_copy = [&] {
        constexpr std::array<char, 4> bases{'A', 'C', 'G', 'T'};
        std::string copy = consensus;
        for (char& base : copy) {
            if (rng() % 10 == 0) {
                base = bases[rng() >> 62];
            }
        }
        return copy;
    };

    cusbf::filter<Config> filter(uint64_t{1} << 24);
    std::unordered_set<std::string> inserted;
    std::vector<std::string> copies;
    for (uint64_t i = 0; i < inserted_copies; ++i) {
        copies.push_back(diverged_copy());
        (void)CUSBF_UNWRAP(filter.insert_sequence(copies.back()));
        for (uint64_t start = 0; start + Config::k <= copy_length; ++start) {
            inserted.insert(copies.back().substr(start, Config::k));
        }
    }
    for (const std::string& copy : copies) {
        ASSERT_TRUE(allOnes(CUSBF_UNWRAP(filter.contains_sequence(copy))));
    }
    // One long query fills whole warps with k-mers that walk the spill chains.
    std::string all_copies;
    for (const std::string& copy : copies) {
        all_copies += copy;
    }
    const auto all_hits = CUSBF_UNWRAP(filter.contains_sequence(all_copies));
    for (uint64_t c = 0; c < copies.size(); ++c) {
        for (uint64_t start = 0; start + Config::k <= copy_length; ++start) {
            ASSERT_EQ(all_hits[c * copy_length + start], 1) << "copy " << c << " k-mer " << start;
        }
    }

    uint64_t negatives = 0;
    uint64_t false_positives = 0;
    for (uint64_t i = 0; i < queried_copies; ++i) {
        const std::string copy = diverged_copy();
        const auto hits = CUSBF_UNWRAP(filter.contains_sequence(copy));
        for (uint64_t start = 0; start < hits.size(); ++start) {
            if (!inserted.contains(copy.substr(start, Config::k))) {
                ++negatives;
                false_positives += hits[start];
            }
        }
    }
    EXPECT_GT(negatives, queried_copies * 100);
    EXPECT_LT(false_positives * 20, negatives);
}

// One insert call races every copy of a repeat into the same few shards, so they can
// all pass the fill check before any of their bits land. Shards must still stop filling
// at their ceiling instead of answering yes to every copy of the family.
TEST_F(BloomFilterTest, ConcurrentRepeatFamilyInsertKeepsFalsePositivesLow) {
    using Config = cusbf::Config<31, 28, 16, 4>;
    constexpr uint64_t copy_length = 200;
    constexpr uint64_t inserted_copies = 1000;
    constexpr uint64_t queried_copies = 1000;
    const std::string consensus = randomDna(copy_length, 5, 0);
    std::mt19937_64 rng(6);
    const auto diverged_copy = [&] {
        constexpr std::array<char, 4> bases{'A', 'C', 'G', 'T'};
        std::string copy = consensus;
        for (char& base : copy) {
            if (rng() % 10 == 0) {
                base = bases[rng() >> 62];
            }
        }
        return copy;
    };

    std::string family;
    std::unordered_set<std::string> inserted;
    for (uint64_t i = 0; i < inserted_copies; ++i) {
        const std::string copy = diverged_copy();
        family += copy;
        family += 'N';
        for (uint64_t start = 0; start + Config::k <= copy_length; ++start) {
            inserted.insert(copy.substr(start, Config::k));
        }
    }
    cusbf::filter<Config> filter(uint64_t{1} << 24);
    (void)CUSBF_UNWRAP(filter.insert_sequence(family));
    const auto found = CUSBF_UNWRAP(filter.contains_sequence(family));
    for (uint64_t start = 0; start < found.size(); ++start) {
        if (family.substr(start, Config::k).find('N') == std::string::npos) {
            ASSERT_EQ(found[start], 1) << "inserted k-mer at " << start;
        }
    }

    uint64_t negatives = 0;
    uint64_t false_positives = 0;
    for (uint64_t i = 0; i < queried_copies; ++i) {
        const std::string copy = diverged_copy();
        const auto hits = CUSBF_UNWRAP(filter.contains_sequence(copy));
        for (uint64_t start = 0; start < hits.size(); ++start) {
            if (!inserted.contains(copy.substr(start, Config::k))) {
                ++negatives;
                false_positives += hits[start];
            }
        }
    }
    EXPECT_GT(negatives, queried_copies * 100);
    EXPECT_LT(false_positives * 20, negatives);
}

template <typename Config>
__global__ void
applyRunToFirstWord(cusbf::filter_block<Config>* shard, uint64_t mask, bool* applied) {
    const uint64_t masks[4] = {mask, 0, 0, 0};
    *applied = cusbf::detail::apply_run<Config>(shard, 0, masks);
}

// Bit 63 holds data in every word but the last, so it counts toward the word ceiling
// there: a word at the ceiling takes no new bit and flags its shard full.
TEST_F(BloomFilterTest, WordCeilingCountsTopBitOutsideLastWord) {
    using Config = cusbf::Config<31, 28, 16, 4>;
    using block = cusbf::filter_block<Config>;
    constexpr int ceiling = Config::shardCeilingBits / 4;
    for (const int held : {ceiling, ceiling - 1}) {
        block shard{};
        // The top held bits, bit 63 among them.
        shard.words[0] = ~uint64_t{0} << (64 - held);
        thrust::device_vector<block> d_shard(1, shard);
        thrust::device_vector<bool> d_applied(1);
        applyRunToFirstWord<Config><<<1, 1>>>(
            thrust::raw_pointer_cast(d_shard.data()),
            uint64_t{1},
            thrust::raw_pointer_cast(d_applied.data())
        );
        CUSBF_CUDA_CALL(cudaDeviceSynchronize());
        const block after = d_shard[0];
        const bool applied = d_applied[0];
        EXPECT_EQ(applied, held < ceiling) << "held " << held;
        EXPECT_EQ(after.words[0], applied ? shard.words[0] | 1 : shard.words[0]) << "held " << held;
        EXPECT_EQ((after.words[3] & block::fullFlag) != 0, !applied) << "held " << held;
    }
}

// A k-mer that differs from an inserted one only in its first base shares all but its
// first s-mer with it, so that s-mer's bits must depend on the substituted base.
TEST_F(BloomFilterTest, FirstBaseSubstitutionIsNotFound) {
    using Config = cusbf::Config<31, 28, 16, 4>;
    constexpr uint64_t num_kmers = 5000;
    const std::string sequence = randomDna(num_kmers + Config::k - 1, 7, 0);

    // Each substituted k-mer stands alone between two invalid bases.
    std::string queries;
    for (uint64_t start = 0; start < num_kmers; ++start) {
        std::string kmer = sequence.substr(start, Config::k);
        kmer[0] = kmer[0] == 'A' ? 'G' : kmer[0] == 'G' ? 'A' : kmer[0] == 'C' ? 'T' : 'C';
        queries += kmer;
        queries += 'N';
    }

    cusbf::filter<Config> filter(uint64_t{1} << 22);
    (void)CUSBF_UNWRAP(filter.insert_sequence(sequence));
    const auto hits = CUSBF_UNWRAP(filter.contains_sequence(queries));

    uint64_t positives = 0;
    for (uint64_t i = 0; i < num_kmers; ++i) {
        positives += hits[i * (Config::k + 1)];
    }
    EXPECT_LT(positives * 10, num_kmers);
}

// Packed s-mer keys must set and test the bits the hash slicing selects, with and
// without the last word's flag bit.
TEST_F(BloomFilterTest, PackedSmerKeysHoldHashBitAddresses) {
    auto check = []<typename Config>() {
        using block = cusbf::filter_block<Config>;
        static_assert(block::packedKeys);
        std::mt19937_64 rng(11);
        for (int n = 0; n < 100000; ++n) {
            const uint64_t hash = rng();
            const uint32_t key = block::smerKey(hash);
            const std::array<uint64_t, 4> expected = {
                block::template hashBitAddress<0>(hash),
                block::template hashBitAddress<1>(hash),
                block::template hashBitAddress<2>(hash),
                block::template hashBitAddress<3>(hash),
            };
            for (uint32_t i = 0; i < 4; ++i) {
                ASSERT_EQ((key >> (8 * i)) & 0xFFu, expected[i])
                    << "hash " << hash << " index " << i;
            }
        }
    };
    check.template operator()<cusbf::Config<31, 25, 18, 4>>();
    check.template operator()<cusbf::Config<31, 25, 18, 4, 256, cusbf::DnaAlphabet, 0>>();
}

TEST_F(BloomFilterTest, LowHashCountFindereInsertQueryAndSpillWork) {
    auto verify = []<typename Config>() {
        using block = cusbf::filter_block<Config>;
        static_assert(block::packedKeys);

        // Packed keys must match hashBitAddress and never hit word 3's fullFlag bit.
        std::mt19937_64 rng(17);
        for (int n = 0; n < 20000; ++n) {
            const uint64_t hash = rng();
            const uint32_t key = block::smerKey(hash);
            const uint64_t expected0 = block::template hashBitAddress<0>(hash);
            ASSERT_EQ(key & 0xFFu, expected0);
            if constexpr (Config::hashCount == 3) {
                const uint64_t expected1 = block::template hashBitAddress<1>(hash);
                const uint64_t expected2 = block::template hashBitAddress<2>(hash);
                ASSERT_EQ((key >> 8) & 0xFFu, expected1);
                ASSERT_EQ((key >> 16) & 0xFFu, expected2);
                if constexpr (block::fullFlag != 0) {
                    ASSERT_LT(expected0, uint64_t{128});
                    ASSERT_LT(expected1, uint64_t{127});
                    ASSERT_LT(expected2, uint64_t{255});
                } else {
                    ASSERT_LT(expected0, uint64_t{128});
                    ASSERT_LT(expected1, uint64_t{128});
                    ASSERT_LT(expected2, uint64_t{256});
                }
            } else if constexpr (Config::hashCount == 2) {
                const uint64_t expected1 = block::template hashBitAddress<1>(hash);
                ASSERT_EQ((key >> 8) & 0xFFu, expected1);
                if constexpr (block::fullFlag != 0) {
                    ASSERT_LT(expected1, (uint64_t{1} << block::sectorBitsLog2) - 1);
                }
            } else if constexpr (block::fullFlag != 0) {
                ASSERT_LT(expected0, (uint64_t{1} << block::sectorBitsLog2) - 1);
            }
        }

        const std::string inserted = randomDna(10000, 19, 0);
        const std::string absent = randomDna(20000, 23, 0);
        cusbf::filter<Config> filter(uint64_t{1} << 17);  // ~13 bits/k-mer
        ASSERT_EQ(CUSBF_UNWRAP(filter.insert_sequence(inserted)), inserted.size() - Config::k + 1);

        const auto posHits = CUSBF_UNWRAP(filter.contains_sequence(inserted));
        EXPECT_TRUE(allOnes(posHits));

        const auto negHits = CUSBF_UNWRAP(filter.contains_sequence(absent));
        const auto fp =
            static_cast<uint64_t>(std::count(negHits.begin(), negHits.end(), uint8_t{1}));
        EXPECT_LT(fp * 100, negHits.size());
    };

    verify.template operator()<cusbf::Config<31, 25, 18, 3>>();
    verify.template operator()<cusbf::Config<31, 25, 18, 3, 256, cusbf::DnaAlphabet, 0>>();
    verify.template operator()<cusbf::Config<31, 25, 18, 2>>();
    verify.template operator()<cusbf::Config<31, 25, 18, 2, 256, cusbf::DnaAlphabet, 0>>();
    verify.template operator()<cusbf::Config<31, 25, 18, 1>>();
    verify.template operator()<cusbf::Config<31, 25, 18, 1, 256, cusbf::DnaAlphabet, 0>>();

    static_assert(cusbf::Config<31, 25, 18>::hashCount == 2);
    static_assert(cusbf::Config<31, 31, 18>::hashCount == 4);
    static_assert(cusbf::recommended_hash_count(31, 25, 18, 5.4) == 1);
    static_assert(cusbf::recommended_hash_count(31, 25, 18, 10.7) == 2);
    static_assert(cusbf::recommended_hash_count(31, 23, 18, 16.0) == 3);
    static_assert(cusbf::recommended_hash_count(31, 25, 18, 21.4) == 4);
    static_assert(cusbf::recommended_hash_count(31, 31, 18, 5.4) == 4);
}

TEST_F(BloomFilterTest, BitPackedAndFusedCountMatchByteQueryAcrossSpillAndTails) {
    auto verify = []<typename Config>() {
        // Deliberately tight filter with repeats so both primary and spill chains fire.
        std::string repeated;
        const std::string unit = randomDna(400, 101, 0);
        for (int i = 0; i < 6; ++i) {
            repeated += unit;
        }
        const std::string unique = randomDna(4093, 202, 0);  // non-multiple of 32/1024
        const std::string absent = randomDna(2051, 303, 0);

        cusbf::filter<Config> filter(uint64_t{1} << 15);  // tight enough to trigger spilling
        ASSERT_GT(CUSBF_UNWRAP(filter.insert_sequence(repeated)), 0ULL);
        ASSERT_GT(CUSBF_UNWRAP(filter.insert_sequence(unique)), 0ULL);

        // Mixed query: positive + N-separated + negative + spilled repeats, odd length.
        const std::string query =
            unique.substr(0, 1500) + "NNN" + absent + "N" + repeated.substr(0, 900) + "ACG";
        const auto byte_hits = CUSBF_UNWRAP(filter.contains_sequence(query));
        const auto bit_hits = CUSBF_UNWRAP(filter.contains_sequence_bitpacked(query));
        const uint64_t fused_count = CUSBF_UNWRAP(filter.count_contains_sequence(query));

        const uint64_t num_kmers = byte_hits.size();
        ASSERT_EQ(bit_hits.size(), (num_kmers + 31ULL) / 32ULL);

        uint64_t expected_count = 0;
        for (uint64_t i = 0; i < num_kmers; ++i) {
            const uint8_t bit = static_cast<uint8_t>((bit_hits[i >> 5] >> (i & 31ULL)) & 1u);
            ASSERT_EQ(bit, byte_hits[i]) << "bit-packed mismatch at k-mer " << i;
            expected_count += byte_hits[i];
        }
        // Padding bits past num_kmers in the last word must be zero.
        const uint32_t rem = static_cast<uint32_t>(num_kmers & 31ULL);
        if (rem != 0u) {
            EXPECT_EQ(bit_hits.back() >> rem, 0u);
        }
        EXPECT_EQ(fused_count, expected_count);
    };

    verify.template operator()<cusbf::Config<31, 23, 18, 1>>();
    verify.template operator()<cusbf::Config<31, 23, 18, 2>>();
    verify.template operator()<cusbf::Config<31, 23, 18, 4>>();
}

TEST_F(BloomFilterTest, LongRecordPerRecordAndAggregateQueriesMatchExactCounts) {
    using Config = cusbf::Config<31, 23, 18, 2>;
    cusbf::filter<Config> filter(uint64_t{1} << 21);

    // Mix of long (>20 KiB, triggers block-cooperative long-record reduction), short, and empty
    // records with unaligned hit offsets.
    const std::string rec0 = randomDna(35001, 401, 0);
    const std::string rec1 = randomDna(15, 402, 0);  // shorter than k -> 0 hits
    const std::string rec2 = randomDna(27017, 403, 0);
    const std::string rec3 = randomDna(19003, 404, 0);

    ASSERT_GT(CUSBF_UNWRAP(filter.insert_sequence(rec0)), 0ULL);
    ASSERT_GT(CUSBF_UNWRAP(filter.insert_sequence(rec2.substr(0, 12000))), 0ULL);

    cusbf::DenseRecordBatchBuilder batch;
    batch.appendRecord(rec0);
    batch.appendRecord(rec1);
    batch.appendRecord(rec2);
    batch.appendRecord(rec3);

    const auto agg = CUSBF_UNWRAP(filter.query_record_batch(batch.view()));

    std::vector<uint64_t> per_record_pos;
    std::vector<uint64_t> manual_pos;
    const auto detailed = CUSBF_UNWRAP(
        filter.query_record_batch(batch.view(), [&](const cusbf::RecordQueryView& view) {
            per_record_pos.push_back(view.positive_kmers);
            uint64_t sum = 0;
            for (uint8_t h : view.hits) {
                sum += h;
            }
            manual_pos.push_back(sum);
        })
    );

    ASSERT_EQ(per_record_pos.size(), 4u);
    EXPECT_EQ(per_record_pos, manual_pos);
    EXPECT_EQ(per_record_pos[0], rec0.size() - Config::k + 1);
    EXPECT_EQ(per_record_pos[1], 0ULL);
    EXPECT_GE(per_record_pos[2], 12000ULL - Config::k + 1);
    EXPECT_EQ(agg.positive_kmers, detailed.positive_kmers);
    EXPECT_EQ(agg.queriedKmers, detailed.queriedKmers);
}

namespace {

std::string reverse_complement_ascii(std::string_view seq) {
    std::string out(seq.size(), 'N');
    for (size_t i = 0; i < seq.size(); ++i) {
        const char c = seq[seq.size() - 1 - i];
        switch (c) {
            case 'A':
            case 'a':
                out[i] = 'T';
                break;
            case 'C':
            case 'c':
                out[i] = 'G';
                break;
            case 'G':
            case 'g':
                out[i] = 'C';
                break;
            case 'T':
            case 't':
                out[i] = 'A';
                break;
            default:
                out[i] = c;
                break;
        }
    }
    return out;
}

std::string make_random_dna(size_t length, uint32_t seed) {
    static constexpr char kBases[] = "ACGT";
    std::mt19937 rng(seed);
    std::uniform_int_distribution<size_t> dist(0, 3);
    std::string seq(length, 'A');
    for (char& c : seq) {
        c = kBases[dist(rng)];
    }
    return seq;
}

std::string make_random_protein(size_t length, uint32_t seed) {
    static constexpr char kAmino[] = "ACDEFGHIKLMNPQRSTVWY";
    std::mt19937 rng(seed);
    std::uniform_int_distribution<size_t> dist(0, 19);
    std::string seq(length, 'A');
    for (char& c : seq) {
        c = kAmino[dist(rng)];
    }
    return seq;
}

}  // namespace

TEST(FilterTest, NonPowerOfTwoFilterCapacityAndRecall) {
    using Config = cusbf::Config<31, 23, 18, 2>;
    // 300,000 bits -> ceil(300000 / 256) = 1172 shards (non-power-of-two).
    cusbf::filter<Config> filter(300'000ULL);
    EXPECT_EQ(filter.num_shards(), 1172ULL);
    EXPECT_EQ(filter.filter_bits(), 1172ULL * 256ULL);

    const std::string pos = make_random_dna(20'000, 101);
    const std::string neg = make_random_dna(40'000, 202);
    ASSERT_TRUE(filter.insert_sequence(pos).has_value());

    const auto pos_hits = filter.contains_sequence(pos);
    ASSERT_TRUE(pos_hits.has_value());
    EXPECT_EQ(pos_hits->size(), pos.size() - Config::k + 1);
    for (size_t i = 0; i < pos_hits->size(); ++i) {
        EXPECT_EQ((*pos_hits)[i], 1u) << "false negative at " << i;
    }

    const auto neg_count = filter.count_contains_sequence(neg);
    ASSERT_TRUE(neg_count.has_value());
    const double fpr =
        static_cast<double>(*neg_count) / static_cast<double>(neg.size() - Config::k + 1);
    EXPECT_LT(fpr, 0.01);
}

TEST(FilterTest, AdaptiveShardCapReducesFprPreservingRecall) {
    using Config = cusbf::Config<31, 23, 18, 2>;
    EXPECT_EQ(cusbf::recommended_shard_cap_bits(1, 6.0), 144u);
    EXPECT_EQ(cusbf::recommended_shard_cap_bits(2, 11.0), 120u);
    EXPECT_EQ(cusbf::recommended_shard_cap_bits(4, 20.0), 128u);

    const std::string pos = make_random_dna(120'000, 303);
    const std::string neg = make_random_dna(250'000, 404);
    const uint64_t filter_bits = 120'000ULL * 11ULL;  // ~11 bpk (non-power-of-two)

    cusbf::filter<Config> default_cap(filter_bits);
    cusbf::filter<Config> tighter_cap(filter_bits, 96u);
    EXPECT_EQ(default_cap.shard_cap_bits(), 144u);
    EXPECT_EQ(tighter_cap.shard_cap_bits(), 96u);

    ASSERT_TRUE(default_cap.insert_sequence(pos).has_value());
    ASSERT_TRUE(tighter_cap.insert_sequence(pos).has_value());

    const uint64_t expected_pos = pos.size() - Config::k + 1;
    EXPECT_EQ(*default_cap.count_contains_sequence(pos), expected_pos);
    EXPECT_EQ(*tighter_cap.count_contains_sequence(pos), expected_pos);

    const uint64_t fp_default = *default_cap.count_contains_sequence(neg);
    const uint64_t fp_tighter = *tighter_cap.count_contains_sequence(neg);
    EXPECT_LE(fp_tighter, fp_default);
    EXPECT_LT(
        static_cast<double>(fp_tighter) / static_cast<double>(neg.size() - Config::k + 1), 0.001
    );
}

TEST(FilterTest, CanonicalDnaStrandInvarianceAndSpillExactness) {
    using Config = cusbf::CanonicalConfig<31, 23, 18, 2>;
    // Include random DNA, palindromic/tie-heavy anchors, and a heavy repeat block that forces
    // full-shard spilling through levels 1 and 2 on a compact filter.
    std::string seq = make_random_dna(16'000, 505);
    const std::string repeat_core = "ACGTACGTATATGCGCACGT";  // 20 bp palindromic-anchor core
    for (int i = 0; i < 400; ++i) {
        seq += repeat_core;
        seq += make_random_dna(20, 600 + i);
    }
    seq += "NNNN";
    seq += make_random_dna(4'000, 707);

    const std::string rc_seq = reverse_complement_ascii(seq);
    const std::string neg = make_random_dna(40'000, 808);

    // 1. Without shard spilling, inserting S or rc(S) must produce bit-identical filter state.
    {
        const std::string clean = make_random_dna(8'000, 509);
        const std::string rc_clean = reverse_complement_ascii(clean);
        cusbf::filter<Config> fwd_clean(1ULL << 20);
        cusbf::filter<Config> rc_clean_filter(1ULL << 20);
        ASSERT_TRUE(fwd_clean.insert_sequence(clean).has_value());
        ASSERT_TRUE(rc_clean_filter.insert_sequence(rc_clean).has_value());
        EXPECT_FLOAT_EQ(fwd_clean.load_factor(), rc_clean_filter.load_factor());
        EXPECT_EQ(*fwd_clean.count_contains_sequence(rc_clean), clean.size() - Config::k + 1);
    }

    // 2. Under heavy repeat spilling (64 KiB filter), concurrent block order can shift which
    //    k-mers spill first by a fraction of a percent, while recall must remain 100% exact.
    cusbf::filter<Config> fwd_filter(1ULL << 19);
    cusbf::filter<Config> rc_filter(1ULL << 19);
    ASSERT_TRUE(fwd_filter.insert_sequence(seq).has_value());
    ASSERT_TRUE(rc_filter.insert_sequence(rc_seq).has_value());

    EXPECT_NEAR(fwd_filter.load_factor(), rc_filter.load_factor(), 0.01f);

    // Querying rc(S) against the filter built from S must achieve 100% recall on every valid k-mer.
    const auto rc_hits = fwd_filter.contains_sequence(rc_seq);
    ASSERT_TRUE(rc_hits.has_value());
    const auto fwd_hits = rc_filter.contains_sequence(seq);
    ASSERT_TRUE(fwd_hits.has_value());
    ASSERT_EQ(rc_hits->size(), seq.size() - Config::k + 1);

    uint64_t expected_valid = 0;
    for (size_t i = 0; i + Config::k <= rc_seq.size(); ++i) {
        const bool valid = rc_seq.substr(i, Config::k).find('N') == std::string::npos;
        if (valid) {
            ++expected_valid;
            EXPECT_EQ((*rc_hits)[i], 1u) << "canonical FN on rc query at " << i;
        } else {
            EXPECT_EQ((*rc_hits)[i], 0u) << "invalid N k-mer reported hit at " << i;
        }
    }
    for (size_t i = 0; i + Config::k <= seq.size(); ++i) {
        const bool valid = seq.substr(i, Config::k).find('N') == std::string::npos;
        EXPECT_EQ((*fwd_hits)[i], valid ? 1u : 0u) << "canonical mismatch on fwd query at " << i;
    }

    EXPECT_EQ(*fwd_filter.count_contains_sequence(rc_seq), expected_valid);
    EXPECT_EQ(*rc_filter.count_contains_sequence(seq), expected_valid);

    const uint64_t neg_fp = *fwd_filter.count_contains_sequence(neg);
    EXPECT_LT(static_cast<double>(neg_fp) / static_cast<double>(neg.size() - Config::k + 1), 0.005);
}

TEST(FilterTest, Wide128BitKmerDnaAndProteinRecallAndFpr) {
    // 1. DNA k = 51 (102 bits -> PackedKmer128), both standard and canonical.
    {
        using Config51 = cusbf::Config<51, 23, 18, 2>;
        using Canon51 = cusbf::CanonicalConfig<51, 23, 18, 2>;
        const std::string seq = make_random_dna(8'000, 901) + "NN" + make_random_dna(4'000, 902);
        const std::string rc_seq = reverse_complement_ascii(seq);
        const std::string neg = make_random_dna(20'000, 903);

        cusbf::filter<Config51> f51(1ULL << 19);
        ASSERT_TRUE(f51.insert_sequence(seq).has_value());
        const auto hits51 = f51.contains_sequence(seq);
        ASSERT_TRUE(hits51.has_value());
        for (size_t i = 0; i + Config51::k <= seq.size(); ++i) {
            const bool valid = seq.substr(i, Config51::k).find('N') == std::string::npos;
            EXPECT_EQ((*hits51)[i], valid ? 1u : 0u) << "DNA k=51 mismatch at " << i;
        }
        EXPECT_LT(
            static_cast<double>(*f51.count_contains_sequence(neg)) /
                static_cast<double>(neg.size() - Config51::k + 1),
            0.005
        );

        cusbf::filter<Canon51> c51(1ULL << 19);
        ASSERT_TRUE(c51.insert_sequence(seq).has_value());
        const auto rc_hits51 = c51.contains_sequence(rc_seq);
        ASSERT_TRUE(rc_hits51.has_value());
        for (size_t i = 0; i + Canon51::k <= rc_seq.size(); ++i) {
            const bool valid = rc_seq.substr(i, Canon51::k).find('N') == std::string::npos;
            EXPECT_EQ((*rc_hits51)[i], valid ? 1u : 0u) << "Canonical DNA k=51 mismatch at " << i;
        }
    }

    // 2. DNA k = 64 (128 bits, findereSpan = 42 > 33, anchorSpan = 44 > 33).
    {
        using Config64 = cusbf::Config<64, 23, 21, 2>;
        const std::string seq = make_random_dna(6'000, 904);
        const std::string neg = make_random_dna(12'000, 905);
        cusbf::filter<Config64> f64(1ULL << 19);
        ASSERT_TRUE(f64.insert_sequence(seq).has_value());
        EXPECT_EQ(*f64.count_contains_sequence(seq), seq.size() - Config64::k + 1);
        EXPECT_LT(
            static_cast<double>(*f64.count_contains_sequence(neg)) /
                static_cast<double>(neg.size() - Config64::k + 1),
            0.005
        );
    }

    // 3. Protein k = 20 (100 bits -> PackedKmer128).
    {
        using Protein20 = cusbf::Config<20, 12, 8, 2, 256, cusbf::ProteinAlphabet>;
        const std::string seq =
            make_random_protein(6'000, 906) + "*" + make_random_protein(3'000, 907);
        const std::string neg = make_random_protein(15'000, 908);
        cusbf::filter<Protein20> fp20(1ULL << 19);
        ASSERT_TRUE(fp20.insert_sequence(seq).has_value());
        const auto hits = fp20.contains_sequence(seq);
        ASSERT_TRUE(hits.has_value());
        for (size_t i = 0; i + Protein20::k <= seq.size(); ++i) {
            const bool valid = seq.substr(i, Protein20::k).find('*') == std::string::npos;
            EXPECT_EQ((*hits)[i], valid ? 1u : 0u) << "Protein k=20 mismatch at " << i;
        }
        EXPECT_LT(
            static_cast<double>(*fp20.count_contains_sequence(neg)) /
                static_cast<double>(neg.size() - Protein20::k + 1),
            0.005
        );
    }

    // 4. 128-bit s-mers: DNA k=51 s=43 (std & canonical with heavy spilling), DNA k=64 s=56 & s=64,
    //    and Protein k=20 s=15 (75-bit s-mer).
    {
        // Repeated motif guarantees primary shard saturation and exercises spill-chain s-mer
        // hashes.
        const std::string motif = make_random_dna(20, 910);
        std::string seq = make_random_dna(4'000, 911) + "N";
        for (int r = 0; r < 60; ++r) {
            seq += motif + make_random_dna(40, 920 + r);
        }
        const std::string rc_seq = reverse_complement_ascii(seq);
        const std::string neg = make_random_dna(16'000, 999);

        using Dna51S43 = cusbf::Config<51, 43, 18, 2>;
        using Canon51S43 = cusbf::CanonicalConfig<51, 43, 18, 2>;
        using Dna64S56 = cusbf::Config<64, 56, 18, 2>;
        using Canon64S64 = cusbf::CanonicalConfig<64, 64, 18, 4>;

        auto check_dna = [&]<typename Cfg>(const char* label) {
            cusbf::filter<Cfg> f(1ULL << 19);
            ASSERT_TRUE(f.insert_sequence(seq).has_value()) << label;
            const std::string& qseq = Cfg::canonical ? rc_seq : seq;
            const auto hits = f.contains_sequence(qseq);
            ASSERT_TRUE(hits.has_value()) << label;
            for (size_t i = 0; i + Cfg::k <= qseq.size(); ++i) {
                const bool valid = qseq.substr(i, Cfg::k).find('N') == std::string::npos;
                EXPECT_EQ((*hits)[i], valid ? 1u : 0u) << label << " mismatch at " << i;
            }
            EXPECT_LT(
                static_cast<double>(*f.count_contains_sequence(neg)) /
                    static_cast<double>(neg.size() - Cfg::k + 1),
                0.005
            ) << label;
        };

        check_dna.template operator()<Dna51S43>("DNA k=51 s=43");
        check_dna.template operator()<Canon51S43>("Canon DNA k=51 s=43");
        check_dna.template operator()<Dna64S56>("DNA k=64 s=56");
        check_dna.template operator()<Canon64S64>("Canon DNA k=64 s=64");

        using Protein20S15 = cusbf::Config<20, 15, 8, 2, 256, cusbf::ProteinAlphabet>;
        const std::string pseq =
            make_random_protein(5'000, 912) + "*" + make_random_protein(3'000, 913);
        const std::string pneg = make_random_protein(15'000, 914);
        cusbf::filter<Protein20S15> fp(1ULL << 19);
        ASSERT_TRUE(fp.insert_sequence(pseq).has_value());
        const auto phits = fp.contains_sequence(pseq);
        ASSERT_TRUE(phits.has_value());
        for (size_t i = 0; i + Protein20S15::k <= pseq.size(); ++i) {
            const bool valid = pseq.substr(i, Protein20S15::k).find('*') == std::string::npos;
            EXPECT_EQ((*phits)[i], valid ? 1u : 0u) << "Protein k=20 s=15 mismatch at " << i;
        }
        EXPECT_LT(
            static_cast<double>(*fp.count_contains_sequence(pneg)) /
                static_cast<double>(pneg.size() - Protein20S15::k + 1),
            0.005
        );
    }
}

TEST(FilterTest, TwoChoicePrimaryRecallSpillCanonicalAndFpr) {
    // Include random DNA, N separators, and heavy repeats to saturate both primary choices
    // and exercise Pass-1+ spilling through spillM and k-mer levels.
    std::string seq = make_random_dna(16'000, 1201);
    const std::string repeat_core = "ACGTACGTATATGCGCACGT";
    for (int i = 0; i < 400; ++i) {
        seq += repeat_core;
        seq += make_random_dna(20, 1300 + i);
    }
    seq += "NNNN";
    seq += make_random_dna(4'000, 1701);
    const std::string rc_seq = reverse_complement_ascii(seq);
    const std::string neg = make_random_dna(50'000, 1801);

    auto verify_cfg = [&]<typename Cfg>(const char* label, uint64_t filter_bits) {
        cusbf::filter<Cfg> f(filter_bits);
        ASSERT_TRUE(f.insert_sequence(seq).has_value()) << label;
        const std::string& qseq = Cfg::canonical ? rc_seq : seq;
        const auto hits = f.contains_sequence(qseq);
        ASSERT_TRUE(hits.has_value()) << label;
        const auto bp = f.contains_sequence_bitpacked(qseq);
        ASSERT_TRUE(bp.has_value()) << label;

        uint64_t expected_valid = 0;
        for (size_t i = 0; i + Cfg::k <= qseq.size(); ++i) {
            const bool valid = qseq.substr(i, Cfg::k).find('N') == std::string::npos;
            if (valid) {
                ++expected_valid;
            }
            EXPECT_EQ((*hits)[i], valid ? 1u : 0u) << label << " byte mismatch at " << i;
            const uint32_t bit = ((*bp)[i >> 5] >> (i & 31u)) & 1u;
            EXPECT_EQ(bit, valid ? 1u : 0u) << label << " bitpacked mismatch at " << i;
        }
        EXPECT_EQ(*f.count_contains_sequence(qseq), expected_valid) << label;
        if (filter_bits >= (1ULL << 19)) {
            const uint64_t fp = *f.count_contains_sequence(neg);
            EXPECT_LT(
                static_cast<double>(fp) / static_cast<double>(neg.size() - Cfg::k + 1), 0.01
            ) << label;
        }
    };

    // Standard H=1, H=2, H=3 with spilling, H=2 without spilling, and canonical H=2.
    verify_cfg.template operator()<
        cusbf::Config<31, 23, 18, 1, 256, cusbf::DnaAlphabet, 25, false, true>>(
        "2c H=1 spill", 1ULL << 19
    );
    verify_cfg.template operator()<
        cusbf::Config<31, 23, 18, 2, 256, cusbf::DnaAlphabet, 25, false, true>>(
        "2c H=2 spill", 1ULL << 19
    );
    verify_cfg.template operator()<
        cusbf::Config<31, 23, 18, 2, 256, cusbf::DnaAlphabet, 0, false, true>>(
        "2c H=2 noSpill", 1ULL << 20
    );
    verify_cfg.template operator()<
        cusbf::Config<31, 23, 18, 3, 256, cusbf::DnaAlphabet, 25, false, true>>(
        "2c H=3 spill", 1ULL << 20
    );
    verify_cfg.template operator()<cusbf::CanonicalConfig<31, 23, 18, 2, 256, 25, true>>(
        "2c canonical H=2", 1ULL << 19
    );

    // Non-grouped query path (s == k -> findereSpan == 1) and RunQueue capacity overflow (m == k
    // -> >36 runs per warp, exercising Pass-1+ retry path).
    verify_cfg.template operator()<
        cusbf::Config<31, 31, 31, 4, 256, cusbf::DnaAlphabet, 0, false, true>>(
        "2c non-grouped queue-overflow", 1ULL << 20
    );

    // Single-shard boundary (shard_a == shard_b == 0 for every k-mer).
    verify_cfg.template operator()<
        cusbf::Config<31, 23, 18, 2, 256, cusbf::DnaAlphabet, 25, false, true>>(
        "2c single-shard", 256ULL
    );

    // Tight-memory FPR check (~7 bpk on 100k random DNA k-mers): 2-choice reduces FPR vs 1-choice.
    {
        using C1 = cusbf::Config<31, 23, 18, 2, 256, cusbf::DnaAlphabet, 25, false, false>;
        using C2 = cusbf::Config<31, 23, 18, 2, 256, cusbf::DnaAlphabet, 25, false, true>;
        const std::string pos = make_random_dna(100'000, 1901);
        const std::string neg_big = make_random_dna(200'000, 1902);
        const uint64_t filter_bits = 700'000ULL;

        cusbf::filter<C1> f1(filter_bits, 144u);
        cusbf::filter<C2> f2(filter_bits, 144u);
        ASSERT_TRUE(f1.insert_sequence(pos).has_value());
        ASSERT_TRUE(f2.insert_sequence(pos).has_value());

        const uint64_t expected_pos = pos.size() - C1::k + 1;
        EXPECT_EQ(*f1.count_contains_sequence(pos), expected_pos);
        EXPECT_EQ(*f2.count_contains_sequence(pos), expected_pos);

        const uint64_t fp1 = *f1.count_contains_sequence(neg_big);
        const uint64_t fp2 = *f2.count_contains_sequence(neg_big);
        EXPECT_LT(fp2, fp1);
    }
}

TEST(FilterTest, WideShardsRecallSpillTwoChoiceAndFpr) {
    using Wide = cusbf::Config<31, 23, 18, 2, 256, cusbf::DnaAlphabet, 25, false, false, true>;
    using WideTwoChoice =
        cusbf::Config<31, 23, 18, 2, 256, cusbf::DnaAlphabet, 25, false, true, true>;

    // 300,000 bits -> ceil(300000 / 512) = 586 shards of two 256-bit blocks, with caps
    // counted over both blocks.
    {
        cusbf::filter<Wide> filter(300'000ULL);
        EXPECT_EQ(filter.num_shards(), 586ULL);
        EXPECT_EQ(filter.filter_bits(), 586ULL * 512ULL);
        EXPECT_EQ(filter.shard_cap_bits(), 288u);
        EXPECT_EQ(cusbf::recommended_shard_cap_bits(2, 11.0, Wide::shardBits), 240u);
    }

    // Random DNA, N separators, and heavy repeats that fill shards past their cap, so
    // k-mers spill and queries read both blocks at every level.
    std::string seq = make_random_dna(16'000, 2201);
    const std::string repeat_core = "ACGTACGTATATGCGCACGT";
    for (int i = 0; i < 400; ++i) {
        seq += repeat_core;
        seq += make_random_dna(20, 2300 + i);
    }
    seq += "NNNN";
    seq += make_random_dna(4'000, 2701);
    const std::string rc_seq = reverse_complement_ascii(seq);
    const std::string neg = make_random_dna(50'000, 2801);

    auto verify_cfg = [&]<typename Cfg>(const char* label, uint64_t filter_bits) {
        cusbf::filter<Cfg> f(filter_bits);
        ASSERT_TRUE(f.insert_sequence(seq).has_value()) << label;
        const std::string& qseq = Cfg::canonical ? rc_seq : seq;
        const auto hits = f.contains_sequence(qseq);
        ASSERT_TRUE(hits.has_value()) << label;
        const auto bp = f.contains_sequence_bitpacked(qseq);
        ASSERT_TRUE(bp.has_value()) << label;

        uint64_t expected_valid = 0;
        for (size_t i = 0; i + Cfg::k <= qseq.size(); ++i) {
            const bool valid = qseq.substr(i, Cfg::k).find('N') == std::string::npos;
            if (valid) {
                ++expected_valid;
            }
            EXPECT_EQ((*hits)[i], valid ? 1u : 0u) << label << " byte mismatch at " << i;
            const uint32_t bit = ((*bp)[i >> 5] >> (i & 31u)) & 1u;
            EXPECT_EQ(bit, valid ? 1u : 0u) << label << " bitpacked mismatch at " << i;
        }
        EXPECT_EQ(*f.count_contains_sequence(qseq), expected_valid) << label;
        if (filter_bits >= (1ULL << 19)) {
            const uint64_t fp = *f.count_contains_sequence(neg);
            EXPECT_LT(
                static_cast<double>(fp) / static_cast<double>(neg.size() - Cfg::k + 1), 0.01
            ) << label;
        }
    };

    // Every s-mer key layout: packed H=1..4 and one address per byte for H=8.
    verify_cfg.template operator()<
        cusbf::Config<31, 23, 18, 1, 256, cusbf::DnaAlphabet, 25, false, false, true>>(
        "wide H=1 spill", 1ULL << 19
    );
    verify_cfg.template operator()<Wide>("wide H=2 spill", 1ULL << 19);
    verify_cfg.template operator()<
        cusbf::Config<31, 23, 18, 2, 256, cusbf::DnaAlphabet, 0, false, false, true>>(
        "wide H=2 noSpill", 1ULL << 20
    );
    verify_cfg.template operator()<
        cusbf::Config<31, 23, 18, 3, 256, cusbf::DnaAlphabet, 25, false, false, true>>(
        "wide H=3 spill", 1ULL << 20
    );
    verify_cfg.template operator()<
        cusbf::Config<31, 23, 18, 4, 256, cusbf::DnaAlphabet, 25, false, false, true>>(
        "wide H=4 spill", 1ULL << 20
    );
    verify_cfg.template operator()<
        cusbf::Config<31, 23, 18, 8, 256, cusbf::DnaAlphabet, 25, false, false, true>>(
        "wide H=8 spill", 1ULL << 20
    );
    verify_cfg.template operator()<cusbf::CanonicalConfig<31, 23, 18, 2, 256, 25, false, true>>(
        "wide canonical H=2", 1ULL << 19
    );
    // 128-bit packed k-mers.
    verify_cfg.template operator()<
        cusbf::Config<51, 43, 18, 2, 256, cusbf::DnaAlphabet, 32, false, false, true>>(
        "wide k=51", 1ULL << 19
    );

    // Non-grouped query path (s == k) and more runs per warp than the run queue holds (m == k).
    verify_cfg.template operator()<
        cusbf::Config<31, 31, 31, 4, 256, cusbf::DnaAlphabet, 0, false, false, true>>(
        "wide non-grouped queue-overflow", 1ULL << 20
    );

    // Two choices on top of wide shards.
    verify_cfg.template operator()<WideTwoChoice>("wide 2c H=2 spill", 1ULL << 19);
    verify_cfg.template operator()<cusbf::CanonicalConfig<31, 23, 18, 2, 256, 25, true, true>>(
        "wide 2c canonical H=2", 1ULL << 19
    );

    // One shard holds every k-mer.
    verify_cfg.template operator()<Wide>("wide single-shard", 512ULL);
    verify_cfg.template operator()<WideTwoChoice>("wide 2c single-shard", 512ULL);

    // Same memory and same bits per block (~4 bpk on 100k random DNA k-mers): wide shards
    // lower the FPR, and two choices lower it again.
    {
        using Narrow = cusbf::Config<31, 23, 18, 2>;
        const std::string pos = make_random_dna(100'000, 2901);
        const std::string neg_big = make_random_dna(1'000'000, 2902);
        const uint64_t filter_bits = 400'000ULL;

        cusbf::filter<Narrow> narrow(filter_bits, 144u);
        cusbf::filter<Wide> wide(filter_bits, 288u);
        cusbf::filter<WideTwoChoice> wide_two_choice(filter_bits, 288u);
        ASSERT_TRUE(narrow.insert_sequence(pos).has_value());
        ASSERT_TRUE(wide.insert_sequence(pos).has_value());
        ASSERT_TRUE(wide_two_choice.insert_sequence(pos).has_value());

        const uint64_t expected_pos = pos.size() - Narrow::k + 1;
        EXPECT_EQ(*narrow.count_contains_sequence(pos), expected_pos);
        EXPECT_EQ(*wide.count_contains_sequence(pos), expected_pos);
        EXPECT_EQ(*wide_two_choice.count_contains_sequence(pos), expected_pos);

        const uint64_t fp_narrow = *narrow.count_contains_sequence(neg_big);
        const uint64_t fp_wide = *wide.count_contains_sequence(neg_big);
        const uint64_t fp_wide_two_choice = *wide_two_choice.count_contains_sequence(neg_big);
        EXPECT_LT(fp_wide, fp_narrow);
        EXPECT_LT(fp_wide_two_choice, fp_wide);
    }
}
