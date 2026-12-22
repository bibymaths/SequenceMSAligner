<img src="docs/assets/logo.png" alt="SequenceMSAligner" width="300">

> [!IMPORTANT]
> **SequenceMSAligner is superseded by [alignwave](https://github.com/bibymaths/alignwave).**
> alignwave is a Rust rewrite that merges this tool and [SequenceAligner](https://github.com/bibymaths/SequenceAligner) into one package. It keeps the same MSA pipeline (gap-penalty grid search, UPGMA guide tree, progressive / FFT-banded / library-extension builders, iterative refinement), reads every record in each FASTA file, and ships as a CLI, a Python package and a browser app. This repository is kept for reference and is no longer developed. Please open new issues on [alignwave](https://github.com/bibymaths/alignwave/issues).

## Moving to alignwave

Install one of:

```sh
cargo install alignwave-cli        # CLI (Rust ≥ 1.90)
pip install alignwave              # Python package
```

Prebuilt binaries for Linux, macOS and Windows, and the single-file browser app (`alignwave-web-<version>.html`), are on the [releases page](https://github.com/bibymaths/alignwave/releases). The browser app is also hosted at <https://bibymaths.github.io/alignwave/>.

| SequenceMSAligner | alignwave |
|---|---|
| `msalign --mode dna --gap_open -10 --gap_extend -0.5 results a.fa b.fa c.fa` | `alignwave msa a.fa b.fa c.fa --gap-open -10 --gap-extend -0.5 --outdir results` |
| one sequence per FASTA file (first record only) | every record of every file; one multi-FASTA file is enough |
| `--mode dna\|protein` | detected automatically; override with `--alphabet dna\|rna\|protein` |
| no gap options → grid search | same: no gap options → grid search (`--ref-gaps` sets the scoring reference) |
| `OMP_NUM_THREADS=N` | `--threads N` |
| `msa.fasta`, CLUSTAL, Newick, identity matrix, consensus, HTML | aligned FASTA, CLUSTAL, Stockholm, Newick, matrices, consensus and PDF/SVG plots, in `--outdir` or one `.awb` bundle; open it with `alignwave view` |

Note that alignwave charges `--gap-open` for the first gap residue and `--gap-extend` for each further one, so the same numbers give slightly different penalties than this tool. Full options: `alignwave msa --help` and [docs/cli.md](https://github.com/bibymaths/alignwave/blob/main/docs/cli.md).

---

# Legacy C++ documentation


**Multiple Sequence Alignment using AVX2 + affine gap combination**

![C++17](https://img.shields.io/badge/C%2B%2B-17-blue.svg) ![CMake](https://img.shields.io/badge/CMake-≥3.10-blue.svg)
[![Doxygen](https://img.shields.io/badge/docs-Doxygen-blue)](https://bibymaths.github.io/SequenceMSAligner/api/index.html)

--- 

## [Documentation](https://bibymaths.github.io/SequenceMSAligner/)

---

## Quick Start

Download the prebuilt Linux x86_64 binary:

```bash
wget https://github.com/bibymaths/SequenceMSAligner/releases/download/v0.9.0/msalign-linux-x86_64
chmod +x msalign-linux-x86_64
````

Run DNA alignment (flags take a space-separated value and use underscores, and must come before the output directory):

```bash
./msalign-linux-x86_64 \
  --mode dna \
  --gap_open -10 \
  --gap_extend -0.5 \
  results \
  seq1.fasta seq2.fasta seq3.fasta
```

Run protein alignment:

```bash
./msalign-linux-x86_64 \
  --mode protein \
  --gap_open -12 \
  --gap_extend -2 \
  results \
  p1.fasta p2.fasta p3.fasta
```

Build from source with CMake:

```bash
git clone https://github.com/bibymaths/SequenceMSAligner.git
cd SequenceMSAligner
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/msalign --mode dna --gap_open -10 --gap_extend -0.5 results seq1.fasta seq2.fasta seq3.fasta
```

--- 

## References

See [REFERENCES](https://bibymaths.github.io/SequenceMSAligner/REFERENCES.html) for full citations.

---