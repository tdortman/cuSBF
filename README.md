# cuSBF

[![Documentation](https://img.shields.io/badge/docs-latest-blue.svg)](https://tdortman.github.io/cuSBF/)
[![arXiv](https://img.shields.io/badge/arXiv-2606.24417-b31b1b.svg)](https://arxiv.org/abs/2606.24417)

cuSBF is a header-only CUDA C++20 [Super Bloom filter](https://www.biorxiv.org/content/10.64898/2026.03.17.712354v1.article-info) for DNA, protein, and custom sequences. It reads raw sequences and FASTA/FASTQ files (plain or gzip) directly and is the companion code for "cuSBF: A Minimizer-Aware Bloom Filter for Genomic Sequence Data on Modern GPUs".

Neighbouring k-mers in a genome share almost all of their bases. cuSBF maps overlapping k-mers into the same GPU memory sector using minimisers and checks overlapping sub-windows (findere). That cuts both memory traffic and false positives far below standard or blocked GPU Bloom filters.

## Performance

All benchmarks index C. elegans (`WBcel235.fna`, 100.3M 31-mers) from raw DNA on the GPU and query random 31-mers (10^9 to 10^11 queries) for FPR. [cuCollections GBBF](https://github.com/NVIDIA/cuCollections) starts from the same raw DNA via a GPU k-mer packer.

### Same FPR (~0.7%): up to 23× faster in 4.3× to 5.1× less memory

![Iso-FPR comparison on RTX 5090 and GH200](./docs/cusbf_vs_cuco_iso_fpr.png)

cuSBF beats GBBF's 0.73% FPR at 128 MiB in 30 MiB with default 1-choice (`s=23, H=1`), or 25 MiB with opt-in 2-choice (`s=21, H=1`). Both fit inside L2 cache on RTX 5090 and GH200. Default 1-choice runs 11× to 23× faster than GBBF on RTX 5090 and 4.1× to 5.8× faster on GH200; the smaller 25 MiB 2-choice layout still runs 7× to 19× faster on RTX 5090.

### Same memory (128 MiB): up to 11.6× faster and 155,000× lower FPR

![Iso-space comparison at 10.7 bpk on RTX 5090 and GH200](./docs/cusbf_vs_cuco_iso_space_10bpk.png)

At equal memory (10.7 bits/k-mer), default cuSBF (`H=2`) runs 7.5× to 11.6× faster than GBBF on RTX 5090 (2.5× to 5.0× on GH200) and cuts FPR by 2,220×. Tightening the spill cap or enabling opt-in 2-choice drops FPR to `4.7 × 10^-8` (155,629× lower than GBBF) and still runs 5.5× to 8.4× faster on RTX 5090.

### False positive rate across GPU and CPU filters

![FPR vs filter size across all GPU, CPU, and theoretical baselines](./docs/fpr_fastx_all_filters.png)

Compared against [CPU Super Bloom](https://github.com/EtienneC-K/SuperBloom), [GBBF](https://github.com/NVIDIA/cuCollections), [Cuckoo-GPU](https://github.com/tdortman/Cuckoo-GPU), [GQF](https://github.com/saltsystemslab/gpu-filters/tree/main/gqf), [TCF](https://github.com/saltsystemslab/gpu-filters/tree/main/bulk-tcf), optimal Standard Bloom, and the single-key `2^-bpk` limit. Findere uses k-mer overlap to sit well below the single-key bound from 5 to 21 bpk and reaches `9 × 10^-11` at 42.8 bpk. On human CHM13 (3.1B 31-mers, 11.0 bpk), cuSBF hits 0.00048% FPR vs 0.32% for GBBF.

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

`cusbf::Config<K, S, M, HashCount, CudaBlockSize, Alphabet, SpillM, Canonical, TwoChoice>` fixes the filter geometry at compile time. Capacity can be any multiple of 256 bits, and both `k` and `s` support up to 64 DNA bases or 25 protein residues. Use `cusbf::recommended_hash_count` and `cusbf::recommended_shard_cap_bits` to pick `H` (1 to 4) and the spill threshold for a bits/k-mer target:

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
