# MEB-E8-KV

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AlbertCodex/meb-e8-kv/blob/main/examples/demo_colab_t4.ipynb)
[![CI](https://github.com/AlbertCodex/meb-e8-kv/actions/workflows/ci.yml/badge.svg)](https://github.com/AlbertCodex/meb-e8-kv/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24950594.svg)](https://doi.org/10.5281/zenodo.24950594)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![CUDA](https://img.shields.io/badge/CUDA-sm__75%20%7C%20sm__80%20%7C%20sm__89%20%7C%20sm__90-76B900.svg)](meb_e8_kv/csrc/meb_e8_kv.cu)

**Data-free 8D `E8` lattice KV-cache compression + dual-mode Minimum Enclosing Ball (MEB) block pruning (`sm_75`–`sm_90` CUDA + drop-in HuggingFace `Cache`).**

| Headline Result (Real Silicon, `1x Tesla T4`) | Value | Context |
| --- | --- | --- |
| **1M-Context KV Footprint** | **`2.68 GiB`** (`2.05 GiB` @ `1.5b`) | `Qwen4-35B-A3B` 10L GQA-8x (`2.0b-Sym`, vs `5.31 GiB` TQ4 / `20.0 GiB` BF16) |
| **1M-Context CUDA Decode Speedup** | **`15.39x`** (`Mode-A`) / **`8.62x`** (`Mode-B 95%`) | `5.35 ms` / `9.55 ms` vs `82.30 ms` `TurboQuant-4bit` Dense |
| **Live 28-Layer Generation Fidelity** | **`97.3%` Top-1** (`3.0b`) / **`93.1%`** (`2.0b-Sym`) | All `28/28` layers compressed on `Qwen2.5-7B-Instruct`, zero calibration |
| **v1.1 Dual-Mode Header Overhead** | **`0` extra bytes** (`400 B` shared header) | Mode-A certified MEB (`L1 <= 1e-4`) + Mode-B budgeted `MEB-Mean` Top-K |

Combines 2-stage orthogonal Rademacher-FWHT rotation, `O(8)` Conway-Sloane 8D `E8` lattice quantization, zero-bit unbiased radial key scaling (`alpha_K = ||dk||^2 / <dk, q_E8>`), and a **v1.1 Dual-Mode MEB block gate** (Mode-A certified 8-step Badoiu-Clarkson pruning + Mode-B zero-extra-byte GQA-aligned Top-K `MEB-Mean` with sink block `0` and tail pinned). Works for Dense, MoE, GQA, and MLA models at any weight precision (`1.4-bit` to `BF16`) with zero offline calibration and zero low-rank truncation.

![MEB-E8-KV Rate-Distortion and Softmax Fidelity on Real Qwen4-35B-A3B](assets/meb_e8_pareto_real_qwen4.png)

![MEB-E8-KV Real Tesla T4 sm_75 Tensor-Core CUDA Latency at 1K to 1M](assets/meb_e8_cuda_1m_t4.png)

## Quickstart

Try it live on a free Tesla T4 in ~2 minutes using [examples/demo_colab_t4.ipynb](examples/demo_colab_t4.ipynb) (Open in Colab badge above), or install directly from GitHub:

```bash
# PyTorch + HuggingFace transformers + automatic CUDA JIT (sm_75..sm_90)
pip install "git+https://github.com/AlbertCodex/meb-e8-kv.git#egg=meb-e8-kv[torch]"

# Or editable local install (CPU-only NumPy codec, tests, and benchmarks)
pip install -e .
```

### 1. Minimal Two-Function API (`compress` + `attention_decode`)

Drop into any PyTorch, NumPy, vLLM, or SGLang decode loop in two calls. Accepts `[H_kv, S, D]` or `[B, H_kv, S, D]` arrays/tensors and dispatches to the compiled Tensor-Core CUDA kernel when given eligible CUDA tensors:

```python
import numpy as np
from meb_e8_kv import compress, attention_decode

k = np.random.randn(2, 2048, 256).astype(np.float32)
v = np.random.randn(2, 2048, 256).astype(np.float32)
q = np.random.randn(16, 256).astype(np.float32)

cache = compress(k, v, bits=2.0, symmetric=True)
# Mode A: Certified MEB pruning (||p_meb - p_dense||_1 <= 1e-4)
out, stats = attention_decode(q, cache, eps_l1=1e-4)
# Mode B (v1.1): Zero-extra-byte budgeted Top-K MEB-Mean (80% skip, GQA-aligned)
out_topk, stats_topk = attention_decode(q, cache, gate_mode="meb_mean_topk", topk_keep_frac=0.20)
print(out.shape, stats, stats_topk)
```

### 2. Drop-in HuggingFace `transformers` Cache

```python
from meb_e8_kv import MEBE8DynamicCache

past_kv = MEBE8DynamicCache(bits=2.0, symmetric=True)
# outputs = model.generate(**inputs, past_key_values=past_kv, max_new_tokens=128)
```

### 3. One-Command Reproduction Benchmark (Colab T4 / Kaggle T4 / RTX 4060 8 GB)

```bash
python benchmarks/bench_meb_e8_vs_tq4.py
```

The script auto-detects the GPU compute capability (`sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`), JIT-compiles [`meb_e8_kv/csrc/meb_e8_kv.cu`](meb_e8_kv/csrc/meb_e8_kv.cu) via `nvcc`, sizes the maximum context length safely (`256K` on 8 GB GPUs like RTX 4060, `1M` on `>= 11 GiB` GPUs like Tesla T4/L4/A100/H100; override with `--max-ctx`), and prints copy-paste Markdown tables for Stage-1 Pareto quality, Stage-2 CUDA numerical parity, and Stage-3 decode latency. Pass `--cpu-smoke` (or run on a CPU-only machine) for fast pure-NumPy verification.

## Real-Model Activation Fidelity

### Hybrid MoE: `Qwen4-35B-A3B` (10 Full-Attention Layers, `D=256`, `GQA-8x`)

**Measurement scope (a):** Held-out real activations extracted across all 10 Full-Attention layers (`L03..L39`, `H_q=16`, `H_kv=2`, `D=256`, `S_eval=2048`, 16 causal queries/layer, `0.0000%` 6-gram overlap across 5 domains on Tesla T4). On these full-rank GQA-8 layers, unquantized rank-48 Q-Weighted SVD stalls at `5.19 dB` (rank-96: `7.36 dB`). Full-rank `MEB-E8-KV` removes the low-rank ceiling and replaces TurboQuant's 1-bit QJL residual tax with zero-bit unbiased radial key scaling.

| Method | All-In `b/elem` | 256K KV (10L) | 1M KV (10L) | Mean SQNR | `dB/bit` | Cosine | Softmax L1 | NIAH Top-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `TurboQuant-4bit` (3b PQ + 1b QJL) | 4.25 | 1360.0 MiB | 5.31 GiB | 20.52 dB | 4.83 | 0.9948 | 0.276 | 100.0% |
| `TurboQuant-3bit` (2b PQ + 1b QJL) | 3.25 | 1040.0 MiB | 4.06 GiB | 14.62 dB | 4.50 | 0.9797 | 0.498 | 99.9% |
| `MEB-E8-1.5b` (K1.25 / V1.75) | 1.64 | 525.6 MiB | 2.05 GiB | 12.90 dB | 7.87 | 0.9681 | 0.561 | 100.0% |
| `MEB-E8-2.0b-Sym` (K2.00 / V2.00) | 2.14 | 685.6 MiB | 2.68 GiB | 16.49 dB | 7.70 | 0.9864 | 0.313 | 99.9% |
| `MEB-E8-2.5b` (K2.00 / V3.00) | 2.64 | 845.6 MiB | 3.30 GiB | 19.11 dB | 7.23 | 0.9917 | 0.313 | 100.0% |
| `MEB-E8-3.0b` (K2.50 / V3.50) | 3.14 | 1005.6 MiB | 3.93 GiB | 22.36 dB | 7.12 | 0.9964 | 0.216 | 99.9% |

Across `10/10` layers, `MEB-E8-2.0b-Sym` beats `TurboQuant-3bit` by `+1.87 dB` (`-37.2%` Softmax L1) at `1.52x` less VRAM, and `MEB-E8-3.0b` beats `TurboQuant-4bit` by `+1.84 dB` (`-21.8%` Softmax L1) at `1.35x` less VRAM.

![Per-Layer SQNR Consistency Across All 10 Real Qwen4-35B-A3B Layers](assets/meb_e8_per_layer_qwen4.png)

### Cross-Architecture All-Attention Dense: `Qwen/Qwen2.5-7B-Instruct` (28/28 Layers, `D=128`, `GQA-7x`)

**Measurement scope (b):** Held-out real multi-domain activations across all `28/28` full-attention dense layers (`L00..L27`, `H_q=28`, `H_kv=4`, `GQA-7x`, `D=128`, `S=2048`, `8` causal queries/layer, 100% data-free, measured on Tesla T4 in `195.7 s`, `8.29 GiB` peak VRAM).

| Method (100% Data-Free) | All-In `b/elem` | Mean SQNR (min..max) | `dB/bit` | Cosine | Softmax L1 | Layer Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `TurboQuant-4bit` (3b PQ + 1b QJL) | 4.250 | 9.74 dB (-5.65..13.47) | 2.29 | 0.91524 | 0.5006 | baseline |
| `TurboQuant-3bit` (2b PQ + 1b QJL) | 3.250 | 3.78 dB (-7.39..7.26) | 1.16 | 0.80958 | 0.8510 | baseline |
| `MEB-E8-1.5b` (K1.25 / V1.75) | 1.639 | 4.41 dB (-0.11..6.88) | 2.69 | 0.82336 | 0.6847 | `14/28` > TQ3 |
| `MEB-E8-2.0b` (K1.50 / V2.50) | 2.142 | 7.00 dB (1.51..9.64) | 3.27 | 0.88689 | 0.5513 | `26/28` > TQ3 |
| **`MEB-E8-2.0b-Sym`** (K2.00 / V2.00) | 2.142 | **8.60 dB** (4.40..10.82) | 4.01 | **0.91560** | **0.3732** | **`28/28` > TQ3** |
| `MEB-E8-2.5b` (K2.00 / V3.00) | 2.642 | **10.54 dB** (7.24..13.51) | 3.99 | 0.94387 | 0.3732 | `14/28` > TQ4 |
| **`MEB-E8-3.0b`** (K2.50 / V3.50) | 3.143 | **13.85 dB** (9.62..16.56) | **4.41** | **0.97292** | **0.2564** | **`27/28` > TQ4** |

Key dense 28-layer findings:

- **`MEB-E8-3.0b` (`3.143 b/elem`, less VRAM than `TQ3` `3.250 b/elem`):** achieves `13.85 dB` vs `TurboQuant-4bit` (`4.250 b/elem`) `9.74 dB` (`+4.11 dB` gain across all 28 layers, winning `27/28` layers with only `L24` trailing `9.62` vs `11.43 dB`) and cuts Softmax L1 nearly in half (`0.2564` vs `0.5006`, `-48.8%`).
- **Layer-0 DC-mean protection (`L00`):** where keys exhibit a strong non-zero channel mean, `TurboQuant-4bit` collapses to `-5.65 dB` and `TurboQuant-3bit` to `-7.39 dB`, whereas block-mean-centered `MEB-E8-3.0b` achieves `+13.47 dB` (`+19.12 dB` gap). Excluding `L00`, `MEB-E8-3.0b` still leads `TurboQuant-4bit` across `L01..L27` by `+3.55 dB` (`13.86` vs `10.31 dB`).
- **`MEB-E8-2.5b` (`2.642 b/elem`, `1.61x` smaller than `TQ4`):** reaches `10.54 dB` (`+0.80 dB` above `TQ4`, winning `14/28` layers).
- **`MEB-E8-2.0b-Sym` (`2.142 b/elem`, half the bitrate of `TQ4`):** reaches `8.60 dB`, sweeping `28/28` layers over `TQ3` (`3.78 dB`, `+4.82 dB`), exceeding `TQ4` output cosine (`0.91560` vs `0.91524`), and lowering Softmax L1 by `-25.4%` below `TQ4` (`0.3732` vs `0.5006`).
- **`MEB-E8-1.5b` (`1.639 b/elem`, half the bitrate of `TQ3`):** reaches `4.41 dB`, beating `TQ3` (`3.78 dB`) on mean SQNR and `14/28` layers.

![Cross-Architecture Dense 28-Layer Fidelity on Real Qwen2.5-7B-Instruct](assets/meb_e8_dense28l_qwen25.png)

### Live 28-Layer End-to-End Autoregressive Decode Parity (`Qwen/Qwen2.5-7B-Instruct`)

To verify multi-step error propagation across all 28 layers during actual autoregressive decoding (not just single-layer attention SQNR), we compressed the entire prompt KV cache across all `28/28` layers and ran `48`-step greedy decoding across 4 real prompts (Python DP coding, modular arithmetic, systems QA, Russian engineering) against exact FP16 on Tesla T4:

| Codec (100% Data-Free) | All-In `b/elem` | Teacher-Forced Top-1 vs FP16 | Mean Free-Running Exact Prefix | Mean Full-Vocab Logit Cosine |
| --- | ---: | ---: | ---: | ---: |
| `TurboQuant-4bit` (all 28L, uncentered) | 4.25 | 0.5% | 0.0 / 47 | 0.17958 |
| `TurboQuant-3bit` (all 28L, uncentered) | 3.25 | 4.3% | 0.0 / 47 | 0.26167 |
| `TurboQuant-4bit + FP16 L00` (`L00` spared) | 4.67 | 92.5% | 18.5 / 47 | 0.89685 |
| **`MEB-E8-2.0b-Sym`** (all 28L compressed) | **2.14** | **93.1%** | **19.5 / 47** | **0.97984** |
| **`MEB-E8-3.0b`** (all 28L compressed) | **3.14** | **97.3%** | **24.0 / 47** | **0.99636** |

Without centering, `TurboQuant-4bit` collapses end-to-end because layer `L00` (`-5.65 dB`) corrupts the residual stream; sparing `L00` in FP16 (`4.67 b/elem`) restores `TurboQuant-4bit` to `92.5%` Top-1 agreement. Even against that `FP16-L00`-protected `TurboQuant-4bit` baseline, `MEB-E8-2.0b-Sym` compresses all 28 layers at `2.18x` lower bitrate (`2.14 b/elem`) and still wins on Top-1 agreement (`93.1%` vs `92.5%`), exact free-running prefix (`19.5` vs `18.5` tokens), and full-vocab logit cosine (`0.97984` vs `0.89685`), while `MEB-E8-3.0b` (`3.14 b/elem`, smaller than `TQ3`) reaches `97.3%` Top-1 agreement and `0.99636` logit cosine.

### v1.1 Dual-Mode Gate (`S=16,384` Live 28-Layer `Qwen/Qwen2.5-7B-Instruct`)

On full-RoPE dense models at `S=16,384`, deterministic worst-case block bounds (including 8/16-band RoPE frequency-split balls, `L_b=16` sub-blocks, and `+0.5078 b/elem` Quest-style coordinate boxes) incur an `O(sqrt(d))` logit gap (`19.6` to `33.3`) and safely fall back to exact dense execution under Mode A (`0.0%` skip, worst `L1 <= 4.00e-9`). **v1.1 Mode-B (`MEB-Mean`)** reuses the exact same `400 B` v1.0 header (`0 B` extra; half the header traffic of Quest's two-vector min/max box) to rank unpinned blocks by `score = q . mu_K` with sink block `0`, tail block `N_blk - 1`, and sliding tail tokens pinned:

| Live 28-Layer `S=16,384` Config (`Qwen2.5-7B-Instruct`, 28/28L) | Header Cost | Actual Skip % | Mean Top-1 vs FP16 | Mean Prefix (/20) | 50%-Depth Fact Kept (5L Probe) | 16K Needles |
| --- | :---: | ---: | ---: | ---: | ---: | :---: |
| `MEB-E8-3.0b` (3.14b) Dense 0% | `400 B` | 0.0% | 56.7% | 9.0 | 100.0% | 2/3 |
| **`MEB-E8-3.0b + MEB-Mean 80%`** | **`400 B` (0B extra)** | 79.7% | **76.7%** (`+18.4`) | **15.3** (`20/20` fact & sum) | **74.4%** | **2/3** |
| `MEB-E8-3.0b + Quest Box 80%` | `2x` header | 79.7% | 58.3% | 9.3 (`11/20` fact & sum) | 73.4% | 2/3 |
| `MEB-E8-3.0b + MEB-Mean 90%` | `400 B` (0B extra) | 89.8% | 45.0% | 9.0 (`20/20` fact) | **68.8%** | 2/3 |
| `MEB-E8-3.0b + Quest Box 90%` | `2x` header | 89.8% | **73.3%** | **12.3** (`20/20` fact) | 63.6% | 2/3 |
| **`MEB-E8-3.0b + MEB-Mean 95%`** | **`400 B` (0B extra)** | 95.3% | **48.3%** (`+15.0`) | **9.7** (`20/20` fact) | **60.2%** (`+9.3`) | **2/3** |
| `MEB-E8-3.0b + Quest Box 95%` | `2x` header | 95.3% | 33.3% | 6.7 (`11/20` fact) | 50.9% | 2/3 |
| `MEB-E8-2.0b-Sym + MEB-Mean 80%` (2.14b) | `400 B` (0B extra) | 79.7% | **55.0%** | **11.0** (`20/20` sum) | - | 2/3 |

- **Use Mode A (`gate_mode="certified"`, `eps_l1=1e-4`):** Partial-RoPE / NoPE / MLA caches and strict error-certificate workloads (`98.4%` to `99.96%` skip on topical/needle workloads, `100.0%` recall, automatic exact dense fallback on diffuse heads).
- **Use Mode B (`gate_mode="meb_mean_topk"`, `topk_keep_frac=0.20`, `gqa_aligned=True`):** Full-RoPE dense models (`Qwen2.5`, `Llama-3`) at long contexts (`>= 16K`), achieving `76.7%` live 28L 16K Top-1 agreement at `80%` skip (`0 B` extra metadata, half the header size of Quest, paired with `3.23x` to `10.15x` sparse CUDA speedup at `80%` to `95%` skip).

![MEB-E8-KV v1.1 16K Attention SQNR, Fact Retention, and Live 28-Layer End-to-End Generation vs Quest Box](assets/meb_e8_v11_16k_e2e_vs_quest.png)

## Real-Silicon Tesla T4 (`sm_75`) Tensor-Core CUDA Latency (`256K / 512K / 1M`)

**Measurement scope (c):** Standalone compiled `sm_75` Tensor-Core kernels ([`meb_e8_kv/csrc/meb_e8_kv.cu`](meb_e8_kv/csrc/meb_e8_kv.cu), `mma.sync.aligned.m16n8k8` with Ozaki FP16-split FP32 precision, `<= 32 KB` SMEM per CTA, zero PyTorch C++ headers, CUDA-Graph safe, `13.04s` `nvcc` compile) benchmarked on Tesla T4 (`14.56 GiB`, measured `240.72 GB/s` GDDR6 copy roofline) for 10-layer `Qwen4-35B-A3B` geometry (`H_q=16`, `H_kv=2`, `D=256`, `B=1`):

- **Stage-1 Exact Numerical Parity:** `7/7` tiers PASS (`cos = 1.000000`, `max abs err <= 7.15e-7`, `MEB max L1 <= 1.47e-8`).
- **Stage-2 Distant Needle Audits (`256K` and `1M`, 15% / 50% / 85% depths):** `6/6` PASS (`100.0%` Top-1 recall, `99.85%` to `99.96%` block skip, `max ||p_meb - p_dense||_1 <= 6.57e-7 <= 1e-4`, `cos = 1.000000`).

### 10-Layer Decode Latency (`B=1`, Tesla T4 `sm_75`)

| Context | TQ4 Dense (ms / GB/s) | TQ3 Dense (ms / GB/s) | TQ4 Ideal 241 GB/s Floor | MEB-E8-1.5b Sparse | MEB-E8-2.0b Sparse | MEB-E8-2.0b-Sym Sparse | 2.0b vs TQ4 | 2.0b vs TQ4 Floor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **256K** | 29.680 ms (48 GB/s) | 27.378 ms (40 GB/s) | 5.924 ms | 2.372 ms | **2.620 ms** (98.3%) | 2.843 ms (10.44x) | **11.33x** | **2.26x** |
| **512K** | 59.427 ms (48 GB/s) | 54.556 ms (40 GB/s) | 11.848 ms | 3.379 ms | **3.830 ms** (98.4%) | 4.128 ms (14.40x) | **15.52x** | **3.09x** |
| **1M** | 117.484 ms (49 GB/s) | 109.298 ms (40 GB/s) | 23.697 ms | 5.149 ms | **5.807 ms** (98.4%) | 6.107 ms (19.24x) | **20.23x** | **4.08x** |

At `1M` tokens, `MEB-E8-2.0b` sparse latency breaks down into `2.572 ms` Stage-1 MEB gate + `2.421 ms` Stage-2/3 E8 decode + `0.116 ms` split-K reduce (`5.807 ms` end-to-end across 10 layers), outperforming even the zero-ALU `240.72 GB/s` TQ4 physical GDDR6 copy floor (`23.697 ms`) by `4.08x`.

### Controlled MEB-Skip Sensitivity (`MEB-E8-2.0b`, 10L `B=1`, End-to-End CUDA)

To separate kernel speed from workload sparsity, we also timed full Stage-1 + Stage-2/3 + Reduce execution at controlled fixed block-skip ratios from `0%` (worst-case dense) through `95%`:

| Context | 0% Skip (Dense) | 80% Skip | 90% Skip | 95% Skip | 98.4% Live | TQ4 Dense | 0% vs TQ4 | 90% vs TQ4 | 95% vs TQ4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **256K** | 40.483 ms | 9.892 ms | 6.175 ms | 4.052 ms | 2.620 ms | 29.680 ms | 0.73x | 4.81x | 7.33x |
| **512K** | 77.100 ms | 19.405 ms | 10.654 ms | 6.689 ms | 3.830 ms | 59.427 ms | 0.77x | 5.58x | 8.88x |
| **1M** | 150.885 ms | 36.358 ms | 19.808 ms | 11.576 ms | 5.807 ms | 117.484 ms | 0.78x | 5.93x | 10.15x |

## Honest Limitations

- **Short contexts (`<= 4K` tokens):** Stage-1 MEB gating adds fixed launch overhead when block counts are small (`1K` decode: `1.395 ms` dense E8 vs `0.500 ms` TQ4). The CUDA runner automatically bypasses Stage-1 for `<= 2K` contexts, and MEB skipping is intended for long contexts (`>= 32K`).
- **`0%`-skip dense Voronoi ALU cost on `sm_75`:** On Turing (`sm_75`), 8D E8 Voronoi lattice decoding carries higher ALU cost per byte than scalar Lloyd-Max LUT lookups. At `0%` block skip (`1M` tokens), `MEB-E8-2.0b` dense runs in `150.885 ms` (`19 GB/s`) versus `TQ4` dense `117.484 ms` (`49 GB/s`), even though its HBM footprint is `2x` smaller (`2.68 GiB` vs `5.31 GiB`). Speedup over `TQ4` relies on MEB pruning (`3.23x` at `80%` skip, `5.93x` at `90%`, `10.15x` at `95%`, `20.23x` at `98.4%`); diffuse heads automatically fall back to exact dense decoding (`||p_meb - p_dense||_1 = 0`).
- **Sub-`1.25 b/elem` QJL crossover:** Below `1.25 b/elem`, E8 vector SQNR crosses below `4.4 dB`, where 1-bit QJL residual debiasing becomes preferable to zero-bit unbiased radial key scaling.
- **Real-prompt full-RoPE deterministic bounds vs. Mode-B Top-K:** At `256K` and `1M`, Mode-A certified CUDA decode speedups (`11.33x` to `20.23x`) require high MEB block skip (`80%` to `98.4%`), as measured on topical needle workloads and controlled `0% / 80% / 90% / 95%` skip sweeps. On non-needle full-RoPE `Qwen2.5-7B-Instruct` (`D=128`) at `S=16,384`, empirical ablation shows that deterministic worst-case bounds (including 8/16-band frequency splits, `L_b=16` sub-blocks, and `+0.5078 b/elem` Quest-style coordinate boxes) retain an irreducible `O(sqrt(d))` logit gap (`19.6` to `33.3`) and safely fall back to exact dense execution under Mode A (`0.0%` skip, worst `L1 <= 4.00e-9`). For full-RoPE dense long contexts, v1.1 provides **Mode-B `MEB-Mean` Top-K** (`gate_mode="meb_mean_topk"`, `0 B` extra header), which trades Theorem 1's deterministic `L1` certificate for controlled `80%` to `95%` skipping (`76.7%` live 28L 16K Top-1 at `80%` skip vs `58.3%` for Quest Box), while the `1.35x` to `2.59x` KV VRAM reduction and rate-distortion gains hold unconditionally on every architecture and context length.

## Method Overview

1. **Zero-byte 2-stage orthogonal Rademacher-FWHT rotation:** spreads outlier channels into near-isotropic coordinates in `O(d log d)` with exact inner-product invariance (`<R q, R k> = <q, k>`).
2. **Data-free 128-token block-mean centering:** subtracts per-block INT8 means (`mu_K`, `mu_V`) at block commit with zero offline calibration (`0.0315 b/elem` per tensor).
3. **`O(8)` Conway-Sloane `E8` lattice + zero-bit unbiased key scaling:** quantizes 8D sub-vectors to `E8` (`G(E8) = 0.071682`) and applies `alpha_K = ||dk||^2 / <dk, q_E8>` to remove softmax temperature shrinkage without a 1-bit QJL residual stream.
4. **v1.1 Dual-Mode MEB block gate:** Mode A computes an 8-step Badoiu-Clarkson core-set center (`mu_K + INT4 delta_bc`) and IEEE round-up full/split radii per 128-token block, certifying `||p_meb - p_dense||_1 <= 1e-4` with automatic exact dense fallback. Mode B (`MEB-Mean` Top-K) reuses the exact same `400 B` header (`0 B` extra) to rank unpinned blocks by `q . mu_K` with sink block `0` and tail pinned for full-RoPE dense long contexts.

## Tier Selection Guide

| Tier | Allocation | All-In `b/elem` | Compression vs BF16 | Recommended Use Case |
| --- | --- | ---: | ---: | --- |
| `1.5b` | `K1.25 / V1.75` | 1.64 | `9.74x` | Tight 8 GB VRAM budgets at 256K+ context; beats `TQ3` on dense 28L mean SQNR at half the bitrate |
| `2.0b-sym` | `K2.00 / V2.00` | 2.14 | `7.47x` | Default balanced tier; beats `TQ3` on `10/10` hybrid and `28/28` dense layers at `1.52x` less VRAM |
| `2.5b` | `K2.00 / V3.00` | 2.64 | `6.05x` | High-fidelity long context; beats `TQ4` on dense 28L mean SQNR (`+0.80 dB`) at `1.61x` less VRAM |
| `3.0b` | `K2.50 / V3.50` | 3.14 | `5.09x` | Near-lossless KV cache; beats `TQ4` on `10/10` hybrid (`+1.84 dB`) and `27/28` dense (`+4.11 dB`) layers at `1.35x` less VRAM |

## Repository Layout

```text
meb_e8_kv/
  api.py            # Top-level compress() and attention_decode() API (NumPy CPU + CUDA dispatch)
  codec.py          # FWHT, Conway-Sloane E8, unbiased radial scaling, MEB gate, MEBE8KVCache
  hf_cache.py       # Drop-in HuggingFace MEBE8DynamicCache (sliding <128 tail, arbitrary H_kv/D)
  cuda_backend.py   # Auto-arch nvcc JIT loader, C-ABI/SMEM validator, wire packers, MEBE8CudaRunner
  csrc/             # Standalone sm_75/sm_80/sm_89/sm_90 Tensor-Core CUDA kernels (meb_e8_kv.cu)
benchmarks/
  bench_meb_e8_vs_tq4.py     # 1-command GPU/CPU reproduction benchmark vs TurboQuant-3b/4b
  bench_synthetic_pareto.py  # Pure-NumPy synthetic Pareto and OOD stress benchmark
tests/
  test_meb_e8_kv.py # Unit tests (FWHT, E8, unbiased scaling, MEB cert, top-level API, HF cache, ABI)
```

## Citation

Technical manuscript: [`paper/meb_e8_kv.pdf`](paper/meb_e8_kv.pdf), [`paper/meb_e8_kv.tex`](paper/meb_e8_kv.tex), and [`paper/meb_e8_kv.md`](paper/meb_e8_kv.md). Machine-readable citation metadata for GitHub and Zenodo indexing is provided in [`CITATION.cff`](CITATION.cff).

```bibtex
@misc{meb_e8_kv_2026,
  title  = {MEB-E8-KV: Data-Free E8 Lattice Quantization with Certified Minimum Enclosing Ball Pruning for Long-Context KV Caches},
  author = {Albert (AlbertCodex)},
  year   = {2026},
  doi    = {10.5281/zenodo.24950594},
  url    = {https://doi.org/10.5281/zenodo.24950594},
  note   = {ORCID: 0009-0003-9197-5128; code: https://github.com/AlbertCodex/meb-e8-kv}
}
```

## License

Released under the [Apache License 2.0](LICENSE).
