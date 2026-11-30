# cuSBF

[![Documentation](https://img.shields.io/badge/docs-latest-blue.svg)](https://tdortman.github.io/cuSBF/)
[![arXiv](https://img.shields.io/badge/arXiv-2606.24417-b31b1b.svg)](https://arxiv.org/abs/2606.24417)

cuSBF is a header-only CUDA C++20 [Super Bloom filter](https://www.biorxiv.org/content/10.64898/2026.03.17.712354v1.article-info) for DNA, protein, and custom sequences. It reads raw sequences and FASTA/FASTQ files (plain or gzip) directly and is the companion code for "cuSBF: A Minimizer-Aware Bloom Filter for Genomic Sequence Data on Modern GPUs".

Neighbouring k-mers in a genome share almost all of their bases. cuSBF maps overlapping k-mers into the same GPU memory sector using minimisers and checks overlapping sub-windows (findere). That cuts both memory traffic and false positives far below standard or blocked GPU Bloom filters.

## Performance

The benchmarks index C. elegans (`WBcel235.fna`, 100.3M 31-mers) and human T2T-CHM13v2.0 (3.1B 31-mers) from raw DNA on the GPU. [cuCollections GBBF](https://github.com/NVIDIA/cuCollections) starts from the same raw DNA through a GPU k-mer packer. Every speed-up below is a range over inserts, positive queries and negative queries.

FPR comes from 10^9 to 10^12 random 31-mers. A few of those are real k-mers of the genome, 21 per 10^12 on C. elegans and 521 on human, and they do not count as false positives.

1-choice is the default layout. 2-choice and wide shards are opt-in, see [Choosing parameters](#choosing-parameters).

### Same FPR: 4.1× to 6.4× less memory, up to 23× faster

![Iso-FPR comparison of cuSBF 1-choice, 2-choice, wide, wide + 2-choice and GBBF on RTX 5090 and GH200, for C. elegans (top) and human CHM13 (bottom)](./docs/cusbf_vs_cuco_iso_fpr.png)

GBBF needs 128 MiB to reach 0.73% FPR on C. elegans. cuSBF gets there in 24 to 30 MiB, which fits in L2 cache on both GPUs. All four variants use `H=1` with spilling off.

| cuSBF variant           | Memory | Faster than GBBF, RTX 5090 | Faster than GBBF, GH200 |
| ----------------------- | ------ | -------------------------- | ----------------------- |
| 1-choice, `s=23`        | 30 MiB | 10× to 23×                 | 4.1× to 5.8×            |
| 2-choice, `s=21`        | 25 MiB | 6.7× to 18×                | 2.8× to 3.9×            |
| wide, `s=21`            | 25 MiB | 7.1× to 16×                | 2.2× to 4.5×            |
| wide + 2-choice, `s=21` | 24 MiB | 4.8× to 14×                | 1.3× to 3.2×            |

On human, GBBF at 8 GiB has 0.0093% FPR and cuSBF matches it in 1.25 to 1.94 GiB. Spilling has to stay on here. Without it, no variant gets below 0.033% at 4 GiB.

| cuSBF variant                | Memory   | Faster than GBBF, RTX 5090 | Faster than GBBF, GH200 |
| ---------------------------- | -------- | -------------------------- | ----------------------- |
| 1-choice, `s=23, H=2`        | 1.94 GiB | 5.9× to 7.0×               | 2.1× to 3.3×            |
| 2-choice, `s=21, H=1`        | 1.44 GiB | 5.8× to 6.6×               | 1.7× to 4.7×            |
| wide, `s=21, H=1`            | 1.62 GiB | 5.4× to 9.4×               | 2.0× to 4.6×            |
| wide + 2-choice, `s=21, H=1` | 1.25 GiB | 4.1× to 6.7×               | 1.1× to 3.2×            |

Wide + 2-choice is the smallest filter on both genomes. It is also the slowest.

### Same memory: up to 11× faster, FPR up to 10.8 million× lower

![Iso-space comparison at equal memory of cuSBF 1-choice, 2-choice, wide, wide + 2-choice and GBBF on RTX 5090 and GH200, for C. elegans at 128 MiB (top) and human CHM13 at 8 GiB (bottom)](./docs/cusbf_vs_cuco_iso_space_10bpk.png)

C. elegans at 128 MiB is 10.7 bits per k-mer. GBBF has 0.73% FPR there. `c` is the spill cap in bits per shard.

| cuSBF variant                 | FPR            | Below GBBF    | Faster than GBBF, RTX 5090 | Faster than GBBF, GH200 |
| ----------------------------- | -------------- | ------------- | -------------------------- | ----------------------- |
| 1-choice, `H=2`               | `3.4 × 10^-6`  | 2,140×        | 7.8× to 11×                | 2.5× to 5.0×            |
| 2-choice, `H=2, c=104`        | `4.5 × 10^-8`  | 164,000×      | 5.7× to 7.3×               | 1.7× to 4.2×            |
| wide, `H=2, c=192`            | `2.9 × 10^-8`  | 255,000×      | 5.6× to 7.8×               | 1.4× to 3.2×            |
| wide + 2-choice, `H=3, c=240` | `6.8 × 10^-10` | 10.8 million× | 3.3× to 6.4×               | 0.91× to 2.8×           |

On the GH200, wide + 2-choice inserts and answers positive queries about 9% slower than GBBF.

Human at 8 GiB is 22 bits per k-mer, where GBBF has 0.0093% FPR.

| cuSBF variant                 | FPR            | Below GBBF   | Faster than GBBF, RTX 5090 | Faster than GBBF, GH200 |
| ----------------------------- | -------------- | ------------ | -------------------------- | ----------------------- |
| 1-choice, `H=2`               | `1.0 × 10^-6`  | 89×          | 7.4× to 9.2×               | 2.5× to 6.3×            |
| 2-choice, `H=3, c=104`        | `2.5 × 10^-10` | 368,000×     | 4.1× to 5.6×               | 0.82× to 3.6×           |
| wide, `H=4, c=208`            | `9.9 × 10^-11` | 937,000×     | 4.3× to 6.8×               | 0.96× to 3.4×           |
| wide + 2-choice, `H=4, c=208` | `7.6 × 10^-11` | 1.2 million× | 4.0× to 5.2×               | 0.62× to 3.7×           |

At this size all three opt-in variants insert slower than GBBF on the GH200.

### False positive rate against filter size

![FPR vs filter size for cuSBF 1-choice, 2-choice, wide and wide + 2-choice against GPU filters, CPU Super Bloom, Standard Bloom and the single-key limit](./docs/fpr_fastx_all_filters.png)

The figure puts cuSBF next to [CPU Super Bloom](https://github.com/EtienneC-K/SuperBloom), [GBBF](https://github.com/NVIDIA/cuCollections), [Cuckoo-GPU](https://github.com/tdortman/Cuckoo-GPU), [GQF](https://github.com/saltsystemslab/gpu-filters/tree/main/gqf), [TCF](https://github.com/saltsystemslab/gpu-filters/tree/main/bulk-tcf), the optimal Standard Bloom filter and the single-key `2^-bpk` limit, all on C. elegans. Findere uses k-mer overlap to sit below the single-key limit from 5 to 21 bpk.

The cuSBF rows are the curves in the figure, with `H` and the spill cap tuned per size:

| bits/k-mer      | 2.7           | 5.4           | 10.7           | 21.4           | 42.8           | 85.7           |
| --------------- | ------------- | ------------- | -------------- | -------------- | -------------- | -------------- |
| GBBF            | 0.62          | 0.12          | `7.3 × 10^-3`  | `2.3 × 10^-4`  | `6.0 × 10^-6`  | `1.9 × 10^-7`  |
| 1-choice        | `3.9 × 10^-3` | `1.0 × 10^-4` | `5.6 × 10^-7`  | `2.0 × 10^-9`  | `2.1 × 10^-10` | `5.8 × 10^-11` |
| 2-choice        | `2.5 × 10^-3` | `1.7 × 10^-5` | `4.5 × 10^-8`  | `3.8 × 10^-10` | `7.6 × 10^-11` | not measured   |
| wide            | `2.5 × 10^-3` | `2.7 × 10^-5` | `2.9 × 10^-8`  | `3 × 10^-12`   | none           | none           |
| wide + 2-choice | `2.1 × 10^-3` | `4.9 × 10^-6` | `6.8 × 10^-10` | none           | none           | not measured   |

"none" means no false positive in 10^12 queries, which puts the rate below `3 × 10^-12`. The wide value at 21.4 bpk rests on 3 false positives.

On human CHM13 at 11.0 bpk, cuSBF has 0.00048% FPR and GBBF 0.32%.

## Quick start

```cpp
#include <cusbf/filter.cuh>

using Config = cusbf::Config<31, 23, 18>;  // k=31, s=23, m=18 (default H=2)

int main() {
    cusbf::filter<Config> filter(1ULL << 24);

    CUSBF_UNWRAP(filter.insert_sequence("ACGTACGTACGTACGTACGTACGTACGTACGT"));
    const auto hits = CUSBF_UNWRAP(filter.contains_sequence("ACGTACGTACGTACGTACGTACGTACGTACGT"));

    CUSBF_UNWRAP(filter.insert_fastx_file("reference.fasta.gz"));
    const auto summary = CUSBF_UNWRAP(filter.query_fastx_file("queries.fastq.gz"));

    (void)hits;
    (void)summary;
    return 0;
}
```

Fallible methods return `cusbf::Result<T>` (`cuda::std::expected<T, Error>`). Use `CUSBF_UNWRAP` to throw on error, `CUSBF_TRY` to propagate inside functions returning `Result`, or check `if (!result)` directly.

### Choosing parameters

`cusbf::Config<K, S, M, HashCount, CudaBlockSize, Alphabet, SpillM, Canonical, TwoChoice, WideShards>` fixes the filter geometry at compile time. Capacity can be any multiple of the shard size, 256 bits by default, and both `k` and `s` support up to 64 DNA bases or 25 protein residues. Use `cusbf::recommended_hash_count` and `cusbf::recommended_shard_cap_bits` to pick `H` (1 to 4) and the spill threshold for a bits/k-mer target:

```cpp
constexpr uint64_t H = cusbf::recommended_hash_count(31, 23, 18, 10.7);       // 2
constexpr uint32_t cap = cusbf::recommended_shard_cap_bits(H, 10.7);          // 120
using TunedConfig = cusbf::Config<31, 23, 18, H>;
cusbf::filter<TunedConfig> filter(96ULL << 23, cap);  // 96 MiB non-power-of-two filter
```

Set `TwoChoice = true` for BlowChoc two-choice placement when FPR matters more than positive-query speed. Each minimiser run picks the cheaper of two candidate shards on insert, which cuts FPR 4× to 12× at 5 to 21 bpk:

```cpp
using LowFprConfig = cusbf::Config<31, 23, 18, 2, 256, cusbf::DnaAlphabet, 25, false, true>;
```

Set `WideShards = true` to double each shard to 512 bits, stored as two 256-bit blocks. An s-mer keeps all of its bits in one block, so a query that misses still reads one 32-byte sector. The k-mers of a minimiser spread over twice the bits and fewer shards overflow. With `H=2` that cuts FPR 4× to 6× at 5 to 21 bpk. Fuller filters gain less. With `H=1` the gain is 2.6× at 5.4 bpk, 1.5× at 2.7 bpk and nothing below 2 bpk.

At 10.7 bpk with `H=2` and the recommended cap, FPR goes from `5.6 × 10^-7` to `1.6 × 10^-7`. Inserts run 14% to 18% slower and positive queries 11% to 14% slower. Filters that keep the default 256-bit shards compile to the same kernels as before. Shard caps count bits over the whole shard, so pass `Config::shardBits` to `recommended_shard_cap_bits`:

```cpp
using WideConfig = cusbf::Config<31, 23, 18, 2, 256, cusbf::DnaAlphabet, 25, false, false, true>;
constexpr uint32_t wide_cap = cusbf::recommended_shard_cap_bits(2, 10.7, WideConfig::shardBits);  // 240
```

Combine `WideShards` with `TwoChoice` when only FPR matters. With `H=3` and a cap of 240 the pair reaches `6.8 × 10^-10` at 10.7 bpk. That is 66× below 2-choice alone and 42× below wide shards alone, each at its best cap. Inserts and positive queries take 1.8× to 3.1× as long as the default:

```cpp
using LowestFprConfig = cusbf::Config<31, 23, 18, 3, 256, cusbf::DnaAlphabet, 25, false, true, true>;
cusbf::filter<LowestFprConfig> filter(128ULL << 23, 240);  // 128 MiB, cap per 512-bit shard
```

For strand-invariant DNA indexing (a k-mer and its reverse complement map to the same bits), use `cusbf::CanonicalConfig`:

```cpp
using CanonConfig = cusbf::CanonicalConfig<31, 23, 18>;
```

Protein and custom alphabets pass `cusbf::ProteinAlphabet` (or a custom alphabet type) as `Alphabet`:

```cpp
using ProteinConfig = cusbf::Config<20, 12, 8, 2, 256, cusbf::ProteinAlphabet>;
```

See the [API documentation](https://tdortman.github.io/cuSBF/) and the [paper](https://arxiv.org/abs/2606.24417) for async device APIs, record batches, custom alphabets, and architecture details.

## Building

Requires Linux (`x86_64` or `aarch64`, WSL2 supported), an NVIDIA GPU (compute capability 8.0+), CUDA Toolkit >= 13.1, a C++20 host compiler (GCC or Clang), Meson, and Ninja. Meson fetches the pinned CCCL 3.7.0 and `libdeflate` dependencies automatically.

```bash
meson setup build
ninja -C build
```

Standalone builds include tests, benchmarks, and the example CLI by default; subproject builds disable them. Pass `-Dbenchmarks=disabled`, `-Dtests=disabled`, or `-Dexamples=disabled` to skip targets, or `-Dparam_sweep=enabled` for the full parameter sweep (208 binaries).
