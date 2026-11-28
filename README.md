# cuSBF

[![Documentation](https://img.shields.io/badge/docs-latest-blue.svg)](https://tdortman.github.io/cuSBF/)
[![arXiv](https://img.shields.io/badge/arXiv-2606.24417-b31b1b.svg)](https://arxiv.org/abs/2606.24417)

cuSBF is a header-only CUDA C++20 [Super Bloom filter](https://www.biorxiv.org/content/10.64898/2026.03.17.712354v1.article-info) for DNA, protein, and custom sequences. It accepts raw sequences and FASTA/FASTQ files (plain or gzip) directly and is the companion code for the paper "cuSBF: A Minimizer-Aware Bloom Filter for Genomic Sequence Data on Modern GPUs".

Neighbouring k-mers in a genome share almost all of their bases. cuSBF groups overlapping k-mers into the same GPU memory sector using minimisers and tests overlapping sub-windows (findere), cutting both memory traffic and false positives far below standard or blocked GPU Bloom filters.

## Performance

Benchmarks below index the C. elegans reference (`WBcel235.fna`, 100.3M 31-mers) from raw DNA on the GPU and measure random FPR over 10^9 random 31-mers. [cuCollections GBBF](https://github.com/NVIDIA/cuCollections) starts from the same raw DNA input via a GPU k-mer packer before its bulk API.

### Same FPR (~0.7%): 4.3× less memory, L2-resident on both GPUs

![Iso-FPR comparison on RTX 5090 and GH200](./docs/cusbf_vs_cuco_iso_fpr.png)

cuSBF matches GBBF's 0.73% FPR at 128 MiB in 30 MiB (`s=23, H=1`, `SpillM=0`, 2.5 bits/k-mer, 0.66% FPR), or 28 MiB (`s=21, H=1`, 2.3 bits/k-mer, 0.69% FPR). That 30 MiB index fits inside L2 cache on both GPUs, reaching **165 / 213 / 269 GKmer/s** (insert / positive / negative query) on RTX 5090 (10.6× to 23.1× faster than GBBF) and **94 / 109 / 142 GKmer/s** on GH200 (4.1× to 5.6× faster). At ~0.02% FPR, cuSBF fits in 64 MiB vs 256 MiB for GBBF.

### Same memory (128 MiB): up to 9,993× lower FPR

![Iso-space comparison at 10.7 bpk on RTX 5090 and GH200](./docs/cusbf_vs_cuco_iso_space_10bpk.png)

At equal memory (10.7 bits/k-mer), cuSBF (`s=23, H=2`) cuts false positives from 0.73% down to 0.00037% (1,957× lower) at **79 / 153 / 193 GKmer/s** on RTX 5090 and **45 / 79 / 133 GKmer/s** on GH200. Tightening the per-shard spill cap to `120` bits (`cusbf::recommended_shard_cap_bits`) pushes FPR down to 0.000073% (**9,993× lower** than GBBF) at 73 / 139 / 178 GKmer/s on RTX 5090.

### False positive rate across GPU and CPU filters

![FPR vs filter size across all GPU, CPU, and theoretical baselines](./docs/fpr_fastx_all_filters.png)

Compared against [CPU Super Bloom](https://github.com/EtienneC-K/SuperBloom) (tuned to `s=23, H=1`), [GBBF](https://github.com/NVIDIA/cuCollections), [Cuckoo-GPU](https://github.com/tdortman/Cuckoo-GPU), [GQF](https://github.com/saltsystemslab/gpu-filters/tree/main/gqf), [TCF](https://github.com/saltsystemslab/gpu-filters/tree/main/bulk-tcf), optimal Standard Bloom, and the single-key `2^-bpk` lower bound. At 10.7 bits/k-mer (`H=2, cap=120`), cuSBF sits more than 500× below the single-key bound (`7.3 × 10^-7`), reaches `6 × 10^-9` at 21.4 bpk (`H=4`), and observes 0 false positives in 10^9 random queries at 42.8 bpk and above. On human CHM13 (3.1B 31-mers, 11.0 bpk), cuSBF reaches 0.00048% FPR vs 0.32% for GBBF.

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

Fallible methods return `cusbf::Result<T>` (`cuda::std::expected<T, Error>`). Use `CUSBF_UNWRAP` in `main` or tests to throw on error, `CUSBF_TRY` to propagate errors inside functions returning `Result`, or inspect `if (!result)` directly.

### Choosing parameters

`cusbf::Config<K, S, M, HashCount, CudaBlockSize, Alphabet, SpillM, Canonical>` sets the filter geometry at compile time. Filter capacity can be any multiple of 256 bits (non-power-of-two sizes are supported via fast-range indexing), and `k` supports up to 64 DNA bases or 25 protein residues (128-bit packed k-mers). For DNA 31-mers (`m=18`), `HashCount` defaults to `2` (`6` to `14` bpk). Let `cusbf::recommended_hash_count` and `cusbf::recommended_shard_cap_bits` tune `H` and the per-shard spill threshold for a target bits/k-mer budget:

```cpp
constexpr uint64_t H = cusbf::recommended_hash_count(31, 23, 18, 10.7);       // 2
constexpr uint32_t cap = cusbf::recommended_shard_cap_bits(H, 10.7);          // 120
using TunedConfig = cusbf::Config<31, 23, 18, H>;
cusbf::filter<TunedConfig> filter(96ULL << 23, cap);  // 96 MiB non-power-of-two filter
```

For strand-invariant DNA indexing (where a k-mer and its reverse complement map to the same bits), use `cusbf::CanonicalConfig`:

```cpp
using CanonConfig = cusbf::CanonicalConfig<31, 23, 18>;
```

Protein and custom alphabets work the same way by passing `cusbf::ProteinAlphabet` (or your own alphabet type) as `Alphabet`:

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
