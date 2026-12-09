# MEB-E8-KV: Data-Free $E_8$ Lattice Quantization with Certified Minimum Enclosing Ball Pruning for Long-Context KV Caches

**Authors:** Albert (`AlbertCodex`), ORCID: `0009-0003-9197-5128`

## Abstract

Long-context Transformer decoding is limited by KV-cache capacity and $O(L)$ memory traffic per token. Data-free quantizers such as TurboQuant combine random rotations with scalar Lloyd–Max quantization and a 1-bit QJL key residual, paying a 1D shaping loss, a $1.0\;\text{b/elem}$ QJL tax, and dense $O(L)$ reads. On held-out activations across all 10 full-attention layers of `Qwen4-35B-A3B` ($H_{\mathrm{kv}}=2$), we first show that post-hoc low-rank KV compression hits a $3.74\text{–}5.46\;\text{dB}$ ceiling even at infinite precision with query-weighted SVD. We then introduce **MEB-E8-KV**, a data-free full-rank codec combining Rademacher–FWHT rotation, per-128-token block-mean centering, online $O(8)$ Conway–Sloane $E_8$ quantization with zero-bit unbiased radial key scaling, and a v1.1 Dual-Mode block gate over a single shared $400\;\text{B}$ header: Mode-A certified Bădoiu–Clarkson MEB pruning ($\|p_{\mathrm{meb}}-p_{\mathrm{dense}}\|_1 \le 10^{-4}$) and Mode-B zero-extra-byte budgeted Top-K `MEB-Mean` selection ($\langle q_{\mathrm{rot}}, \mu_K^{(b)}\rangle$, sink and tail pinned). On `Qwen4-35B-A3B` ($10/10$ hybrid full-attention layers, $d=256$), `MEB-E8-KV-3.0b` ($3.143\;\text{b/elem}$) beats TurboQuant-4bit ($4.250\;\text{b/elem}$) on 10/10 layers ($22.36$ vs. $20.52\;\text{dB}$) at $1.35\times$ less VRAM, while `MEB-E8-KV-2.0b-Sym` ($2.142\;\text{b/elem}$) beats TurboQuant-3bit on 10/10 layers ($16.49$ vs. $14.62\;\text{dB}$). On all-attention dense `Qwen/Qwen2.5-7B-Instruct` ($28/28$ full-attention layers, $H_q=28, H_{\mathrm{kv}}=4, d=128$), `MEB-E8-KV-3.0b` beats TurboQuant-4bit on 27/28 layers ($13.85$ vs. $9.74\;\text{dB}$, $+4.11\;\text{dB}$) while cutting Softmax $\ell_1$ nearly in half ($0.2564$ vs. $0.5006$), and `MEB-E8-KV-2.0b-Sym` sweeps 28/28 layers over TurboQuant-3bit ($8.60$ vs. $3.78\;\text{dB}$) while lowering Softmax $\ell_1$ by $25.4\%$ below TurboQuant-4bit. At $S=16{,}384$ on full-RoPE `Qwen/Qwen2.5-7B-Instruct`, we establish empirically that deterministic worst-case bounds (frequency-split balls, $L_b=16$ sub-blocks, and coordinate boxes) face an $O(\sqrt{d})$ logit gap ($19.6\text{–}33.3$) and fall back to exact dense execution, whereas zero-extra-byte Mode-B `MEB-Mean` reaches $76.7\%$ live 28-layer end-to-end Top-1 agreement at $80\%$ skip ($20/20$ exact prefix on 50%-depth fact retrieval and natural summary) versus $58.3\%$ for Quest Min/Max boxes ($2\times$ header size), and $48.3\%$ versus $33.3\%$ at $95\%$ skip. On Tesla T4, compiled `sm_75` Tensor-Core CUDA decodes 256K tokens in $2.620\;\text{ms}$ ($2.843\;\text{ms}$ for `2.0b-Sym`) and 1M in $5.807\;\text{ms}$ ($6.107\;\text{ms}$ for `2.0b-Sym`), running $11.33\times$ and $20.23\times$ faster than Tensor-Core TurboQuant-4bit ($117.484\;\text{ms}$ at 1M) and beating its ideal $240.72\;\text{GB/s}$ GDDR6 floor by $2.26\times$ and $4.08\times$ with $100.0\%$ needle recall.

## 1. Introduction

Autoregressive decoding at 256K to 1M token contexts shifts inference from compute-bound weight matrix multiplication to memory-bound KV-cache storage and reads. Even for a hybrid Mixture-of-Experts model such as `Qwen4-35B-A3B`, where 30 of 40 layers use constant-state recurrent attention and only 10 layers retain full attention with $H_{\mathrm{kv}}=2$ and $d=256$, an uncompressed BF16 KV cache occupies $5.00\;\text{GiB}$ at 256K tokens and $20.00\;\text{GiB}$ at 1M tokens. For dense models such as Llama-3-70B (80 layers, $H_{\mathrm{kv}}=8$, $d=128$), BF16 KV storage reaches $80.00\;\text{GiB}$ at 256K and $320.00\;\text{GiB}$ at 1M; even with pretrained Multi-Head Latent Attention (MLA) in DeepSeek-V3 (61 layers, 576 latent and rotary coordinates per token), the 1M cache still consumes $68.62\;\text{GiB}$. At every decode step, exact dense attention reads the entire cache from device memory, imposing a linear $O(L)$ bandwidth wall.

Online data-free quantization avoids the offline calibration sets and channel-outlier sensitivity of earlier KV quantizers such as KIVI [6] and KVQuant [5]. In particular, TurboQuant [12] applies a random orthogonal rotation so coordinates follow an isotropic marginal distribution, quantizes each coordinate independently with a scalar Lloyd–Max codebook, and appends a 1-bit QJL sketch to the key residual to remove inner-product bias. This construction is simple and data-oblivious, but it leaves two structural inefficiencies. First, scalar quantization incurs the $1.53\;\text{dB}$ high-rate space-filling loss of 1D cubic Voronoi cells relative to the Shannon rate–distortion limit, and QJL consumes a full $1.0\;\text{bit/elem}$ on keys solely to correct mean-squared-error (MSE) norm shrinkage. Second, TurboQuant performs dense attention over every stored token, reading $4.25\;\text{b/elem}$ all-in at 4-bit precision ($5.31\;\text{GiB}$ at 1M on `Qwen4-35B-A3B`), which overflows an $8\;\text{GB}$ consumer GPU alongside quantized model weights at 256K and faces a hard $23.70\;\text{ms}$ GDDR6 bandwidth floor at 1M on a Tesla T4 ($240.72\;\text{GB/s}$) regardless of kernel compute speed.

An alternative line of work reduces KV dimension post-hoc via low-rank projection or singular value decomposition (SVD). Under aggressive Grouped-Query Attention (GQA), however, pretraining already compresses many query heads onto few KV heads. When we audit held-out activations of `Qwen4-35B-A3B` ($H_q=16$, $H_{\mathrm{kv}}=2$), rank-48 joint projections capture only $42.4\%$ of held-out energy and suffer an unquantized Eckart–Young attention ceiling of $3.74\text{–}5.46\;\text{dB}$, even when weighted by the exact calibration query covariance. Post-hoc low-rank truncation therefore fails whenever pretraining has already removed cross-head redundancy, including both extreme GQA models and the compressed latent vector $c_t^{KV}$ of DeepSeek MLA.

We address both bottlenecks with **MEB-E8-KV**, a data-free, full-rank KV-cache compression and certified sparse attention codec. Our contributions are threefold.

First, we characterize the spectral ceiling of post-hoc low-rank KV compression under extreme GQA ($H_{\mathrm{kv}}=2$) on held-out 10-layer `Qwen4-35B-A3B` activations under a zero-leakage protocol ($0.0000\%$ 6-gram overlap), establishing why full-rank quantization is necessary on extreme GQA and how it composes multiplicatively with pretrained MLA bottlenecks.

Second, we replace scalar quantization and 1-bit QJL with zero-byte two-stage Rademacher–FWHT rotation, online per-128-token block-mean centering, $O(8)$ Conway–Sloane $E_8$ lattice quantization, and zero-bit unbiased radial key scaling ($\alpha_K = \|\Delta k\|_2^2 / \langle \Delta k, q_{E_8}\rangle$). We prove that radial key scaling yields an exactly unbiased inner-product estimator under Haar-orthogonal rotation and derive the exact variance condition under which it dominates 1-bit QJL at equal key bitrate. Combined with a differential 8-step Bădoiu–Clarkson Minimum Enclosing Ball header and IEEE FP16 round-up split radii, we provide a Dual-Mode block gate over the same $400\;\text{B}$ header: Mode-A proves a deterministic bound $\|p_{\mathrm{meb}} - p_{\mathrm{dense}}\|_1 \le \varepsilon$ with automatic dense fallback for diffuse heads, while Mode-B (`MEB-Mean`) executes zero-extra-byte budgeted Top-K selection via $\langle q_{\mathrm{rot}}, \mu_K^{(b)}\rangle$ for full-RoPE dense long contexts.

Third, we evaluate **MEB-E8-KV** across two distinct real architectures (all 10 full-attention layers of hybrid MoE `Qwen4-35B-A3B` at $d=256$ and all 28 full-attention layers of dense `Qwen/Qwen2.5-7B-Instruct` at $d=128$) and in standalone compiled `sm_75` Tensor-Core CUDA kernels on a Tesla T4 across 1K to 1M contexts. On `Qwen4-35B-A3B`, **MEB-E8-KV** improves attention efficiency from $4.50\text{–}4.83\;\text{dB/bit}$ (TurboQuant) to $7.12\text{–}7.87\;\text{dB/bit}$ and beats TurboQuant-4bit on 10/10 layers at $1.35\times$ less memory. On dense `Qwen/Qwen2.5-7B-Instruct`, `MEB-E8-KV-3.0b` beats TurboQuant-4bit by $+4.11\;\text{dB}$ across 27/28 layers ($+19.12\;\text{dB}$ on `L00`, where online block-mean centering avoids TurboQuant's non-zero key-mean collapse), and `MEB-E8-KV-2.0b-Sym` sweeps 28/28 layers over TurboQuant-3bit by $+4.82\;\text{dB}$. In compiled `sm_75` CUDA, **MEB-E8-KV** achieves $5.807\;\text{ms}$ 10-layer decode at 1M tokens ($6.107\;\text{ms}$ for `2.0b-Sym`; $20.23\times$ and $19.24\times$ faster than Tensor-Core TurboQuant-4bit, and $4.08\times$ and $3.88\times$ faster than its ideal $240.72\;\text{GB/s}$ GDDR6 floor) with $100.0\%$ distant needle recall and verified $\ell_1$ error at most $6.57\times 10^{-7}$.

## 2. Preliminaries

### 2.1 Rate–Distortion Bounds and Lattice Shaping Gain

Consider an i.i.d. Gaussian vector $x \sim \mathcal{N}(0, \sigma^2 I_d)$ compressed at rate $R$ bits per coordinate. Shannon's rate–distortion theorem [7] bounds the minimum achievable per-coordinate MSE by $D_{\mathrm{Sh}}(R) = \sigma^2 2^{-2R}$. For high-rate quantization using an $n$-dimensional lattice $\Lambda \subset \mathbb{R}^n$, Zador's asymptotic formula [11] gives

$$D_{\Lambda}(R) \approx G(\Lambda) \cdot 2\pi e \cdot \sigma^2 2^{-2R},$$

where $G(\Lambda)$ is the dimensionless normalized second moment of the Voronoi cell of $\Lambda$. Any 1D scalar quantizer uses interval cells with $G(\mathbb{Z}) = \frac{1}{12} \approx 0.083333$, whereas the asymptotic high-dimensional spherical limit is $G_\infty = \frac{1}{2\pi e} \approx 0.058550$, creating an irreducible space-filling penalty of $10\log_{10}(G(\mathbb{Z})/G_\infty) = 1.53\;\text{dB}$.

The 8-dimensional Gosset lattice

$$E_8 = D_8 \cup \left(D_8 + \tfrac{1}{2}\mathbf{1}_8\right), \qquad D_8 = \left\{ z \in \mathbb{Z}^8 : \sum_{i=1}^8 z_i \equiv 0 \pmod{2} \right\},$$

achieves the optimal sphere packing in $\mathbb{R}^8$ [10] and normalized second moment $G(E_8) = 0.071682$ [3]. Its Voronoi cell captures $0.65\;\text{dB}$ of lattice packing gain over $\mathbb{Z}^8$ while also exploiting 8D radial concentration (spherical shaping), placing $E_8$ lattice quantization within $0.88\;\text{dB}$ of the Shannon limit across $1.5\text{–}3.0\;\text{b/elem}$. Nearest-point decoding in $E_8$ requires only $O(8)$ arithmetic operations via Conway and Sloane's coset algorithm [2].

### 2.2 TurboQuant and 1-Bit QJL Inner-Product Debiasing

TurboQuant [12] (arXiv:2504.19874, reference implementation released under Apache 2.0) defines two data-oblivious online vector quantizers. Given a unit-normalized vector $x \in \mathbb{R}^d$ and a random orthogonal matrix $\Pi \in O(d)$, `TurboQuant_mse` computes $y = \Pi x$ and applies an optimal $b$-bit scalar Lloyd–Max quantizer independently to each coordinate, exploiting the concentration of coordinates toward $\mathcal{N}(0, 1/d)$. Because an MSE-optimal quantizer satisfies $\mathbb{E}[\|\hat{y}\|_2^2] < \|y\|_2^2$, inner-product estimates $\langle \Pi q, \hat{y}\rangle$ exhibit multiplicative shrinkage bias toward zero.

To restore unbiased inner products, `TurboQuant_prod` allocates $b-1$ bits per coordinate to `TurboQuant_mse` to produce $\hat{y}$, computes the residual $r = y - \hat{y}$, and stores a 1-bit Quantized Johnson–Lindenstrauss (QJL) sketch $z = \operatorname{sgn}(S r) \in \{-1,+1\}^d$ together with $\|r\|_2$, where $S \in \mathbb{R}^{d \times d}$ has i.i.d. $\mathcal{N}(0,1)$ entries. The inner product is estimated as

$$\widehat{\langle q, k\rangle}_{\mathrm{TQ}} = \langle \Pi q, \hat{y}\rangle + \sqrt{\frac{\pi}{2}}\,\frac{\|r\|_2}{d}\,\langle S \Pi q, z\rangle.$$

While unbiased, this two-stage design spends $1.0\;\text{bit/elem}$ of key storage on $z$ and an additional FP16 scalar for $\|r\|_2$, reducing the primary quantizer rate from $b$ to $b-1$ bits (e.g., 2-bit scalar + 1-bit QJL for 3-bit keys, 3-bit scalar + 1-bit QJL for 4-bit keys) while leaving attention memory reads strictly dense at $O(L)$.

### 2.3 Minimum Enclosing Balls and Coresets

Given a finite set $P = \{x_1, \dots, x_m\} \subset \mathbb{R}^d$, the Minimum Enclosing Ball (MEB) problem seeks a center $c \in \mathbb{R}^d$ minimizing $r(c) = \max_{x \in P} \|x - c\|_2$. Bădoiu and Clarkson [1] proved that every point set in $\mathbb{R}^d$ admits a coreset of size $\lceil 2/\varepsilon \rceil$, independent of both $m$ and $d$, whose MEB expands to cover $P$ within factor $1+\varepsilon$. Their iterative algorithm initializes $c_1 \in P$ and updates

$$x_{i_t} = \arg\max_{x \in P} \|x - c_t\|_2, \qquad c_{t+1} = c_t + \frac{1}{t+1}(x_{i_t} - c_t).$$

After $T$ steps ($T=8$ in our codec), the iterate $c_T$ provides a tight enclosing center in $O(T m d)$ time without solving a quadratic program. For certified pruning, any candidate center $c$ paired with the exact realized radius $r \ge \max_{x \in P}\|x - c\|_2$ yields a sound Cauchy–Schwarz upper bound $\langle q, x\rangle \le \langle q, c\rangle + \|q\|_2 r$ for every $x \in P$, independent of how close $c$ is to the global MEB optimum.

## 3. Geometric Limits of Low-Rank KV Compression under Extreme GQA

Before designing a full-rank codec, we test whether post-hoc low-rank KV compression can match multi-bit quantization on modern extreme-GQA architectures. We extract real hidden states and attention projections from all 10 full-attention layers (`L03, L07, ..., L39`) of `Qwen4-35B-A3B` ($H_q=16$, $H_{\mathrm{kv}}=2$, GQA ratio $8\times$, $d=256$ split into $64$ partial-RoPE dimensions and $192$ NoPE dimensions, $d_v=256$). To eliminate calibration leakage, calibration ($S_{\mathrm{cal}}=2048$) and evaluation ($S_{\mathrm{eval}}=2048$ plus 16 causal queries per layer) sequences are drawn from strictly disjoint five-domain text splits with verified $0.0000\%$ 6-gram overlap.

We first evaluate unquantized ($\infty$-bit) projection of held-out $K_{\mathrm{nope}}$ and $V$ onto calibration-fitted rank-$r$ subspaces. In Table 1, a shared MQA-16 latent $c^{KV}$ of rank $r=48$ captures only $42.4\%$ of held-out energy across the 10 layers ($56.2\%$ on $K_{\mathrm{nope}}$, $41.6\%$ on $V$, dropping to $23.7\%$ on $V$ in layer `L35`). By the Eckart–Young–Mirsky theorem, truncating fraction $1 - E_r$ of isotropic energy imposes an irreducible distortion ceiling $\operatorname{SQNR}_{\max}(r) \approx -10\log_{10}(1 - E_r)$. For $E_{48}(V)=0.416$, raw value SQNR is bounded near $2.34\;\text{dB}$, yielding an unquantized joint attention-output SQNR ceiling of $3.74\;\text{dB}$ at $r=48$ ($1.44\;\text{dB}$ on `L35`), $3.93\;\text{dB}$ at $r=64$, and $5.27\;\text{dB}$ at $r=96$.

To rule out the possibility that unweighted Frobenius SVD discards key directions aligned with real queries, we also solve the zero-leakage query-weighted projection problem using the disjoint calibration query covariance $G_Q^{(h)} = \mathbb{E}_{\mathrm{cal}}[q_{\mathrm{nope}} q_{\mathrm{nope}}^\top] \in \mathbb{R}^{192 \times 192}$:

$$\min_{\operatorname{rank}(\hat{K}_{\mathrm{nope}}) \le r} \big\|(K_{\mathrm{nope}} - \hat{K}_{\mathrm{nope}}) (G_Q^{(h)})^{1/2}\big\|_F^2,$$

giving each KV head its own separate rank-$r$ basis for $K_{\mathrm{nope}}$ and separate rank-$r$ basis for $V$, while keeping $K_{\mathrm{rope}}$ exact and using infinite coordinate precision.

**Table 1:** Held-out unquantized ($\infty$-bit) low-rank SVD ceilings across all 10 full-attention layers (`L03–L39`) of `Qwen4-35B-A3B` ($H_{\mathrm{kv}}=2$, $0.0000\%$ 6-gram overlap) compared against quantized full-rank `MEB-E8-KV-2.0b-Sym`. Even separate-head $Q$-weighted SVD with infinite precision fails to exceed $7.54\;\text{dB}$.

| Rank $r$ | Joint Energy | Unw. $K_{\mathrm{nope}}$ $Q$-En. | $Q$-Wtd. $K_{\mathrm{nope}}$ $Q$-En. | Unw. $K$-Only Ceil. | Unw. Sep.-Head KV | $Q$-Wtd. Sep.-Head KV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $r = 48$ | $42.4\%$ | $83.3\%$ | $83.7\%$ | $9.87\;\text{dB}$ | $5.46\;\text{dB}$ | $5.19\;\text{dB}$ |
| $r = 64$ | $48.0\%$ | $87.1\%$ | $87.1\%$ | $11.60\;\text{dB}$ | $6.13\;\text{dB}$ | $5.85\;\text{dB}$ |
| $r = 96$ | $56.6\%$ | $92.4\%$ | $92.0\%$ | $14.72\;\text{dB}$ | $7.54\;\text{dB}$ | $7.36\;\text{dB}$ |
| Joint MQA-16 SVD ($r=48/64/96$) | $42.4 / 48.0 / 56.6\%$ | | | | $3.74 / 3.93 / 5.27\;\text{dB}$ | |
| **Full-Rank `MEB-E8-KV-2.0b-Sym` ($2.142\;\text{b/elem}$, quantized)** | $100\%$ | | | | **$16.49\;\text{dB}$** | |

Table 1 shows two clear results. First, although $Q$-metric weighting captures $83.7\%$ of query-weighted $K_{\mathrm{nope}}$ energy at $r=48$, the separate-head KV attention ceiling remains $5.19\;\text{dB}$ ($5.46\;\text{dB}$ unweighted), and even at $r=96$ reaches only $7.36\;\text{dB}$ ($7.54\;\text{dB}$ unweighted), far below the $16.49\;\text{dB}$ achieved by full-rank quantization at $2.142\;\text{b/elem}$. Second, $Q$-weighted SVD slightly underperforms unweighted SVD by $-0.27\;\text{dB}$ at $r=48$ ($-0.18\;\text{dB}$ at $r=96$) on strictly disjoint evaluation text because cross-domain query shift rotates the top eigenvectors of $G_Q$ relative to unseen queries, and key weighting cannot remedy full-rank truncation on $V$.

These results separate two regimes. Post-hoc low-rank compression works on Multi-Head Attention (MHA) models with many redundant KV heads, or when the bottleneck is learned jointly during pretraining as in DeepSeek MLA [4], where $c_t^{KV} = W^{DKV} h_t \in \mathbb{R}^{512}$ compresses MHA by $56.9\times$ before inference. Once pretraining has already saturated the KV projection dimension, either via extreme GQA ($H_{\mathrm{kv}}=2$) or via an MLA latent $c_t^{KV}$, post-hoc rank reduction hits an immediate spectral wall. Full-rank quantization avoids this ceiling altogether and compounds multiplicatively on top of pretrained MLA latents.

## 4. MEB-E8-KV

**MEB-E8-KV** operates entirely in an orthogonally rotated domain so that keys and values never undergo per-token inverse transforms during decoding. At decode time, the query is rotated once in $O(H_q d \log d)$, Stage 1 scans compact per-block MEB headers to prune provably negligible blocks, Stages 2–3 decode active $E_8$ lattice codes and accumulate online-softmax outputs in the rotated domain, and Stage 4 applies a single inverse transform per query head.

### 4.1 Rademacher–FWHT-256 and Data-Free Block-Mean Centering

For every head vector $x \in \mathbb{R}^d$ ($d=256$, or any power of two divisible by 8), we apply a deterministic two-stage Rademacher–Walsh–Hadamard transform:

$$R(x) = H_d D_2 H_d D_1 x, \qquad H_d = \frac{1}{\sqrt{d}} H_2^{\otimes \log_2 d}, \qquad D_1, D_2 = \operatorname{diag}(\pm 1),$$

with independent fixed pseudorandom sign masks $(D_1, D_2)$ for $K$ and $V$. Because $H_d^\top H_d = I_d$ and $D_i^2 = I_d$, $R$ is strictly orthogonal: $\langle R_K q, R_K k\rangle = \langle q, k\rangle$ and $R_V^\top(R_V v) = v$. Unlike dense random orthogonal matrices requiring $O(d^2)$ storage and compute, $R$ requires zero stored matrix bytes, executes in $O(d \log d)$, and mixes channel outliers and RoPE/NoPE energy disparities into near-isotropic 8D subvectors, extending randomized Hadamard incoherence from weight quantization [9] to online KV-cache encoding.

At every committed block $\mathcal{B}_b$ of $L_b = 128$ tokens, we compute the empirical block means $\mu_K^{(b)} = \frac{1}{L_b}\sum_{t \in \mathcal{B}_b} k_{\mathrm{rot},t}$ and $\mu_V^{(b)} = \frac{1}{L_b}\sum_{t \in \mathcal{B}_b} v_{\mathrm{rot},t}$, and quantize each symmetrically to signed INT8 plus an FP16 scale ($258\;\text{B/head/block}$). Subtracting $\mu_K^{(b)}$ and $\mu_V^{(b)}$ removes both global DC components ($7.21\%$ of $K_{\mathrm{nope}}$ energy on `Qwen4-35B-A3B`) and local topical drift online with zero calibration data. During attention, $\langle q_{\mathrm{rot}}, \mu_K^{(b)}\rangle$ is evaluated once per block rather than 128 times, and the value block mean is folded once via $\sum_{t \in \mathcal{B}_b} p_t \mu_V^{(b)} = (\sum_{t \in \mathcal{B}_b} p_t)\mu_V^{(b)}$.

**Table 2:** Exact metadata accounting for `MEB-E8-KV` versus TurboQuant at $d=256, H_{\mathrm{kv}}=2, L_b=128$. CUDA pads the $398\;\text{B}$ K-MEB header by $2\;\text{B}$ to $400\;\text{B} = 25 \times \texttt{uint4}$ for 16-byte coalesced loads, bringing CUDA metadata to $18.28125\;\text{B/tok/L}$ ($0.1428\;\text{b/elem}$).

| Metadata Component | Per-Head Size | Amortized $\text{B/tok/L}$ | Amortized $\text{b/elem}$ |
| :--- | :---: | :---: | :---: |
| Per-token FP16 scales ($\alpha_K, \alpha_V$) | $4\;\text{B} / \text{tok}$ | $8.0000$ | $0.0625$ |
| Block mean $\mu_K$ (INT8 256D + FP16) | $258\;\text{B} / 128\;\text{tok}$ | $4.0312$ | $0.0315$ |
| MEB center delta $\delta_{\mathrm{bc}}$ (INT4 256D + FP16) | $130\;\text{B} / 128\;\text{tok}$ | $2.0312$ | $0.0159$ |
| Block mean $\mu_V$ (INT8 256D + FP16) | $258\;\text{B} / 128\;\text{tok}$ | $4.0312$ | $0.0315$ |
| MEB radii ($r_{\mathrm{full}}, r_{\mathrm{lo}}, r_{\mathrm{hi}}, r_{\mathrm{qjl}}$) + flags | $10\;\text{B}$ ($12\;\text{B}$ CUDA) | $0.1562$ ($0.1875$) | $0.0012$ ($0.0015$) |
| **`MEB-E8-KV` Total Metadata** | $4\;\text{B/tok} + 656\;\text{B/blk}$ | **$18.2500$ ($18.2812$)** | **$0.1426$ ($0.1428$)** |
| TurboQuant-3b/4b Metadata | $16\;\text{B} / \text{tok}$ | $32.0000$ | $0.2500$ |

As detailed in Table 2, amortizing block means and MEB headers over $L_b=128$ tokens yields $0.1426\;\text{b/elem}$ total metadata ($0.1428\;\text{b/elem}$ in CUDA), which is $1.75\times$ smaller than TurboQuant's $0.2500\;\text{b/elem}$ metadata overhead.

### 4.2 Online $O(8)$ Conway–Sloane $E_8$ Quantization and Zero-Bit Unbiased Radial Key Scaling

Each centered residual $\Delta x \in \{\Delta k, \Delta v\} \subset \mathbb{R}^{256}$ is normalized by its per-token FP16 RMS and partitioned into 32 contiguous 8D subvectors $x^{(g)} \in \mathbb{R}^8$. Each subvector is scaled by a universal rate-dependent constant $s^*(R)$ calibrated once on synthetic i.i.d. $\mathcal{N}(0, I_8)$ samples (requiring zero model data) and quantized via Conway and Sloane's exact $O(8)$ nearest-$E_8$ decoder $Q_{E_8}$ [2]: round to the nearest even-sum integer point $y_0 \in D_8$ by flipping the single coordinate with largest rounding error if parity is odd, repeat on $s^*(R) x^{(g)} - \frac{1}{2}\mathbf{1}_8$ to obtain $y_1 \in D_8 + \frac{1}{2}\mathbf{1}_8$, and return the closer candidate in Euclidean distance. The number of $E_8$ lattice points on shell $m$ of squared norm $2m$ follows Jacobi's identity $N_m = 240\sigma_3(m)$, where $\sigma_3(m) = \sum_{d \mid m} d^3$. Concatenating the 32 rescaled subvectors forms $q_{E_8} \in \mathbb{R}^{256}$.

For values, we store the standard MMSE reconstruction scale $\alpha_V = \langle \Delta v, q_{E_8}\rangle / \|q_{E_8}\|_2^2$ in FP16. For keys, storing $\alpha_{\mathrm{MMSE}}$ shrinks inner products by $\cos^2\theta$, where $\theta = \angle(\Delta k, q_{E_8})$. Instead, we store the radial inner-product scale in the same FP16 slot using zero extra bits:

$$\alpha_K \triangleq \frac{\|\Delta k\|_2^2}{\langle \Delta k, q_{E_8}\rangle} = \frac{\|\Delta k\|_2}{\|q_{E_8}\|_2 \cos\theta}.$$

**Proposition 1 (Zero-Bit Unbiased Radial Key Scaling and QJL Variance Crossover).** *Fix $q, \Delta k \in \mathbb{R}^d$ with $\Delta k \neq 0$, and let $U \sim \mathrm{Haar}(O(d))$ be a random orthogonal matrix. Write $v = U \Delta k$, $q_{\mathrm{rot}} = U q = \frac{\langle q, \Delta k\rangle}{\|\Delta k\|_2^2} v + q_\perp$ with $\langle q_\perp, v\rangle = 0$, and let $q_{E_8} = Q(v)$ be any deterministic quantizer of $v$ satisfying $\langle v, q_{E_8}\rangle > 0$ with angle $\theta = \angle(v, q_{E_8})$ and relative MMSE $\operatorname{NSR} = \sin^2\theta$. Define $\widehat{\Delta k} = \alpha_K q_{E_8}$. Then:*

1. *Unbiasedness:* $\mathbb{E}_U[\langle q_{\mathrm{rot}}, \widehat{\Delta k}\rangle] = \langle q, \Delta k\rangle$.
2. *Conditional variance:* Conditioned on $v$,
$$\operatorname{Var}_U\!\left(\langle q_{\mathrm{rot}}, \widehat{\Delta k}\rangle \,\middle|\, v\right) = \frac{\|q_\perp\|_2^2 \|\Delta k\|_2^2}{d - 1}\,\tan^2\theta = \frac{\|q_\perp\|_2^2 \|\Delta k\|_2^2}{d - 1}\,\frac{\operatorname{NSR}}{1 - \operatorname{NSR}}.$$
3. *Comparison to 1-bit QJL:* At equal key bitrate $R_K$, 1-bit QJL applied to the MMSE residual $r = v - \alpha_{\mathrm{MMSE}} Q_{R_K-1}(v)$ (with $\|r\|_2^2 = \|\Delta k\|_2^2 \operatorname{NSR}(R_K-1)$) has exact conditional variance
$$\operatorname{Var}_{\mathrm{QJL}}\!\left(\widehat{\langle q_{\mathrm{rot}}, v\rangle} \,\middle|\, q_{\mathrm{rot}}, v\right) = \frac{1}{d}\!\left(\frac{\pi}{2}\|q\|_2^2 \|r\|_2^2 - \langle q_{\mathrm{rot}}, r\rangle^2\right).$$
For uncorrelated queries ($\langle q_{\mathrm{rot}}, r\rangle^2 \ll \|q\|_2^2\|r\|_2^2$), zero-bit radial scaling achieves strictly lower inner-product variance than 1-bit QJL whenever
$$\frac{\operatorname{NSR}(R_K)}{1 - \operatorname{NSR}(R_K)} < \frac{\pi}{2}\,\operatorname{NSR}(R_K - 1).$$

*Proof.* Decompose $q_{E_8}$ orthogonally with respect to $v$:

$$q_{E_8} = \frac{\langle v, q_{E_8}\rangle}{\|v\|_2^2}\, v + e_\perp, \qquad \langle v, e_\perp\rangle = 0, \qquad \|e_\perp\|_2 = \|q_{E_8}\|_2 \sin\theta.$$

Multiplying by $\alpha_K = \|v\|_2^2 / \langle v, q_{E_8}\rangle$ gives $\widehat{\Delta k} = v + \alpha_K e_\perp$. Since $\langle q_{\mathrm{rot}}, v\rangle = \langle q, \Delta k\rangle$ and $\langle v, e_\perp\rangle=0$, the inner-product error is purely orthogonal:

$$\langle q_{\mathrm{rot}}, \widehat{\Delta k}\rangle - \langle q, \Delta k\rangle = \alpha_K \langle q_\perp, e_\perp\rangle.$$

Because $U$ is Haar-distributed on $O(d)$, conditioning on $v = U \Delta k$ leaves the stabilizer $O(v^\perp)$ invariant, so $q_\perp$ is uniformly distributed on the sphere of radius $\|q_\perp\|_2$ inside the $(d-1)$-dimensional subspace $v^\perp$. Since $e_\perp$ and $\alpha_K$ depend only on $v$, $\mathbb{E}[q_\perp \mid v] = 0$ and $\operatorname{Cov}(q_\perp \mid v) = \frac{\|q_\perp\|_2^2}{d-1} P_{v^\perp}$. Taking expectations yields $\mathbb{E}[\langle q_{\mathrm{rot}}, \widehat{\Delta k}\rangle \mid v] = \langle q, \Delta k\rangle$ and

$$\operatorname{Var}\!\left(\langle q_{\mathrm{rot}}, \widehat{\Delta k}\rangle \,\middle|\, v\right) = \frac{\|q_\perp\|_2^2}{d-1}\,\alpha_K^2 \|e_\perp\|_2^2 = \frac{\|q_\perp\|_2^2 \|v\|_2^2}{d-1}\,\frac{\sin^2\theta}{\cos^2\theta} = \frac{\|q_\perp\|_2^2 \|\Delta k\|_2^2}{d-1}\,\frac{\operatorname{NSR}}{1 - \operatorname{NSR}}.$$

For 1-bit QJL, the estimator adds $\frac{1}{d}\sum_{j=1}^d Y_j$ where $Y_j = \sqrt{\frac{\pi}{2}}\|r\|_2 \operatorname{sgn}(\langle s_j, r\rangle)\langle s_j, q_{\mathrm{rot}}\rangle$ and $s_j \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, I_d)$. Since $\operatorname{sgn}(\langle s_j, r\rangle)^2 = 1$ almost surely, $\mathbb{E}[Y_j^2 \mid q_{\mathrm{rot}}, r] = \frac{\pi}{2}\|r\|_2^2\mathbb{E}[\langle s_j, q_{\mathrm{rot}}\rangle^2] = \frac{\pi}{2}\|q\|_2^2\|r\|_2^2$, while $\mathbb{E}[Y_j \mid q_{\mathrm{rot}}, r] = \langle q_{\mathrm{rot}}, r\rangle$. Averaging $d$ independent terms gives the stated QJL variance, and comparing the two variances with $\|q_\perp\|_2 \le \|q\|_2$ yields the crossover inequality. $\square$

Under high-rate lattice scaling $\operatorname{NSR}(R) \approx c\, 4^{-R}$, sacrificing $1\;\text{bit/elem}$ to QJL inflates $\operatorname{NSR}(R_K - 1) \approx 4\,\operatorname{NSR}(R_K)$, so the right-hand side of the crossover inequality is roughly $2\pi\,\operatorname{NSR}(R_K)$. For $E_8$ at $R_K \ge 1.25\;\text{b/elem}$, empirical vector SQNR exceeds $7\;\text{dB}$ ($\operatorname{NSR} \le 0.20$, $1/(1-\operatorname{NSR}) \le 1.25$), so radial scaling reduces inner-product variance by roughly $5\times$ relative to 1-bit QJL at equal key rate. To prevent variance spikes on pathological outlier tokens with small $\cos\theta$, we clamp $\alpha_K \le 1.35\,\|\Delta k\|_2 / \|q_{E_8}\|_2$ (activating only when $\cos\theta < 0.74$).

### 4.3 Certified Bădoiu–Clarkson MEB Pruning and v1.1 Dual-Mode Gate

For each committed block $\mathcal{B}_b$ of $L_b=128$ reconstructed rotated keys $\{\hat{k}_t\}_{t \in \mathcal{B}_b}$, we execute 8 steps of the Bădoiu–Clarkson coreset update to compute $c_{\mathrm{bc}}^{(b)}$, quantize the differential offset $\delta_{\mathrm{bc}}^{(b)} = \mathrm{INT4}(c_{\mathrm{bc}}^{(b)} - \mu_K^{(b)})$ ($130\;\text{B/head/block}$), and form the exact wire center $c_{\mathrm{meb}}^{(b)} = \mu_K^{(b)} + \delta_{\mathrm{bc}}^{(b)}$. We then compute three IEEE-754 FP16 round-up radii (scaled by $1.0001$ before rounding toward $+\infty$):

$$r_{\mathrm{full}}^{(b)} \ge \max_{t \in \mathcal{B}_b} \|\hat{k}_t - c_{\mathrm{meb}}^{(b)}\|_2, \qquad r_{\mathrm{lo}}^{(b)} \ge \max_{t \in \mathcal{B}_b} \|\hat{k}_{t,\mathrm{lo}} - c_{\mathrm{meb},\mathrm{lo}}^{(b)}\|_2, \qquad r_{\mathrm{hi}}^{(b)} \ge \max_{t \in \mathcal{B}_b} \|\hat{k}_{t,\mathrm{hi}} - c_{\mathrm{meb},\mathrm{hi}}^{(b)}\|_2,$$

where $\mathrm{lo}$ and $\mathrm{hi}$ denote the first and second 128-dimensional halves of $\mathbb{R}^{256}$. For any scaled rotated query $q_{\mathrm{rot}} = d^{-1/2} R_K q$, Cauchy–Schwarz on both the full space and the two 128D halves gives a sound block logit upper bound:

$$U_b \triangleq \langle q_{\mathrm{rot}}, c_{\mathrm{meb}}^{(b)}\rangle + \min\!\Big(\|q_{\mathrm{rot}}\|_2\, r_{\mathrm{full}}^{(b)},\; \|q_{\mathrm{rot},\mathrm{lo}}\|_2\, r_{\mathrm{lo}}^{(b)} + \|q_{\mathrm{rot},\mathrm{hi}}\|_2\, r_{\mathrm{hi}}^{(b)}\Big) \ge \max_{t \in \mathcal{B}_b} \langle q_{\mathrm{rot}}, \hat{k}_t\rangle.$$

**Theorem 1 (Certified $\ell_1$ Softmax Mass Error).** *Let $s_t = \langle q_{\mathrm{rot}}, \hat{k}_t\rangle$ for $t \in \{0,\dots,L-1\}$ be the quantized dense attention logits, $p_{\mathrm{dense}} = \operatorname{softmax}(s)$, and $Z = \sum_{t=0}^{L-1} e^{s_t - m_{\mathrm{lb}}}$. Suppose Stage 1 pins a non-empty subset of blocks $\mathcal{P}$ (specifically sink block $0$, tail block $N_{\mathrm{blk}}-1$, and $b^* = \arg\max_b U_b$), scores all tokens in $\mathcal{P}$ exactly to compute $m_{\mathrm{lb}} = \max_{t \in \mathcal{P}} s_t$ and $Z_{\mathrm{lb}} = \sum_{t \in \mathcal{P}} e^{s_t - m_{\mathrm{lb}}}$, and prunes any unpinned subset $\mathcal{D} \subseteq \{0,\dots,N_{\mathrm{blk}}-1\} \setminus \mathcal{P}$ satisfying*

$$M_{\mathcal{D}}^{\mathrm{ub}} \triangleq \sum_{b \in \mathcal{D}} L_b \exp(U_b - m_{\mathrm{lb}}) \le \frac{\varepsilon}{2}\, Z_{\mathrm{lb}}.$$

*Let $p_{\mathrm{meb}}$ be the softmax distribution normalized over the surviving tokens $\mathcal{A} = \{0,\dots,L-1\} \setminus \bigcup_{b \in \mathcal{D}} \mathcal{B}_b$. Then $\|p_{\mathrm{meb}} - p_{\mathrm{dense}}\|_1 \le \varepsilon$.*

*Proof.* Let $M_{\mathcal{D}} = \sum_{b \in \mathcal{D}} \sum_{t \in \mathcal{B}_b} e^{s_t - m_{\mathrm{lb}}}$ be the true unnormalized probability mass of dropped tokens. By the block upper bound, $s_t \le U_b$ for all $t \in \mathcal{B}_b$, so $M_{\mathcal{D}} \le M_{\mathcal{D}}^{\mathrm{ub}}$. Since $\mathcal{P} \subseteq \{0,\dots,L-1\}$ and every exponential term is positive, $Z_{\mathrm{lb}} \le Z$. For $t \in \mathcal{A}$, $p_{\mathrm{meb},t} = \frac{p_{\mathrm{dense},t}}{1 - M_{\mathcal{D}}/Z} \ge p_{\mathrm{dense},t}$, whereas $p_{\mathrm{meb},t} = 0$ for $t \notin \mathcal{A}$. Therefore,

$$\|p_{\mathrm{meb}} - p_{\mathrm{dense}}\|_1 = \sum_{t \notin \mathcal{A}} p_{\mathrm{dense},t} + \sum_{t \in \mathcal{A}} \left(\frac{1}{1 - M_{\mathcal{D}}/Z} - 1\right) p_{\mathrm{dense},t} = \frac{M_{\mathcal{D}}}{Z} + \frac{M_{\mathcal{D}}/Z}{1 - M_{\mathcal{D}}/Z}\left(1 - \frac{M_{\mathcal{D}}}{Z}\right) = 2\frac{M_{\mathcal{D}}}{Z} \le 2\frac{M_{\mathcal{D}}^{\mathrm{ub}}}{Z_{\mathrm{lb}}} \le \varepsilon. \quad \square$$

We set $\varepsilon = 10^{-4}$ by default for Mode A (`gate_mode="certified"`). Unlike heuristic query-aware page selectors such as Quest [8], which bound per-page coordinates with axis-aligned min/max boxes and retain a fixed top-$k$ budget without an error guarantee, Theorem 1 adapts the active block count per query under a strict $\ell_1$ certificate. In our CUDA implementation, Stage 1 avoids sorting $N_{\mathrm{blk}}$ bounds by accumulating block-mass sums across a fixed 16-bucket threshold ladder $\tau \in [8.0, 31.0]$ in warp-parallel reductions and selecting the tightest bucket satisfying the mass bound. Because diffuse attention heads cannot prune most blocks without violating Theorem 1, Stage 1 automatically triggers a contiguous Dense fallback whenever surviving blocks exceed $60\%$ ($85\%$ in the reference NumPy evaluator), guaranteeing exact dense parity ($\ell_1 = 0$) with zero pruning risk.

**Mode B: Zero-Extra-Byte Budgeted Top-K (`MEB-Mean`).** On dense full-RoPE models (Section 5.6), high-dimensional within-block key spread inflates every deterministic worst-case upper bound by $O(\sqrt{d})$, causing Mode A to remain safely in exact dense fallback. To enable controlled $80\%\text{–}95\%$ block skipping on full-RoPE models without adding a single metadata byte, **MEB-E8-KV v1.1** reuses the INT8 block key mean $\mu_K^{(b)}$ already stored inside the v1.0 $400\;\text{B}$ header (`0 B` extra; half the header size of Quest's two-vector min/max box). Mode B (`gate_mode="meb_mean_topk"`) unconditionally pins sink block $0$, last compressed block $N_{\mathrm{blk}}-1$, and any uncompressed sliding tail tokens, scores every remaining block by its exact rotated expected logit $S_{h,b} = \langle q_{\mathrm{rot},h}, \mu_K^{(b)}\rangle$, and retains the top-$k$ blocks matching the target skip budget ($k = \max(2, \mathrm{round}((1-\text{skip})\cdot N_{\mathrm{blk}}))$). Under Grouped-Query Attention (`gqa_aligned=True`), query heads sharing a KV head $g$ compute shift-invariant group scores $G_{g,b} = \max_{h \in H_g} (S_{h,b} - \bar{S}_h)$, where $\bar{S}_h = \frac{1}{N_{\mathrm{blk}}}\sum_{b'} S_{h,b'}$, selecting one shared coalesced block subset per KV head while preventing flat heads from diluting a single retrieval head's peak.

### 4.4 Hardware-Aligned `sm_75` CUDA Layout and Architectural Composability

The head dimension $d = 256 = 32 \times 8$ maps directly onto a 32-lane CUDA warp: lane $\ell \in \{0,\dots,31\}$ owns the $\ell$-th 8D $E_8$ lattice group of every token, eliminating cross-lane exchanges during dequantization. For Stage 1, each block's K-MEB header packs $\mu_K$ ($256\;\text{B}$), $\delta_{\mathrm{bc}}$ ($128\;\text{B}$), scales, four FP16 radii, flags, and $2\;\text{B}$ of padding into a `static_assert`-checked $400\;\text{B}$ struct (`25 x uint4`) loaded via coalesced 16-byte streaming instructions (`ld.global.cs.v4.u32`). Across an $8\times$ GQA group sharing one KV head, Stage 1 reads each $400\;\text{B}$ header once for all 8 query heads ($6.25\;\text{B/tok/L}$, or $2.28\%$ of `MEB-E8-KV-2.0b` KV traffic) and emits an 8-bit group head-activity mask for Stage 2–3.

To eliminate variable-length Huffman branching in CUDA, our kernel implements a fixed-width algebraic Voronoi quantizer on the quotient $E_8 / T^r E_8$ [3], where $T = I_4 \otimes H_2$ ($H_2 = \bigl[\begin{smallmatrix}1&1\\1&-1\end{smallmatrix}\bigr]$) satisfies $T^2 = 2I_8$ and maps $E_8$ to an index-16 sublattice ($|\det T| = 16$). Using an LLL-reduced unimodular Smith Normal Form basis $B$ of $E_8$ ($|\det B|=1$, $2B \in \mathbb{Z}^{8\times 8}$), $T(E_8)$ has diagonal invariant factors $(1,1,1,1,2,2,2,2)$, so $E_8 / T^r E_8$ contains $2^{4r}$ codewords indexed by $u \in \mathbb{Z}_{2^{\lfloor r/2\rfloor}}^4 \times \mathbb{Z}_{2^{\lceil r/2\rceil}}^4$. Decoding computes $2y = 2Bu$ (and $Ty$ when $r$ is odd) in exact INT32 arithmetic, dual-issuing alongside FP32 on Turing `sm_75`, and projects to the Voronoi fundamental region via

$$q = y - T^r Q_{E_8}\!\left(T^{-r}(y - d_{\mathrm{dith}})\right),$$

with a fixed tie-breaking dither $d_{\mathrm{dith}}$. Pairing $4r$-bit Voronoi codes ($r \in \{3,4,5,6,7\}$) with an optional 2-bit $\chi_8$ radial multiplier covers all 11 fixed-width bitrates from $10$ to $30\;\text{bits/8D}$ ($1.25\text{–}3.75\;\text{b/elem}$ in $0.25\;\text{b/elem}$ steps), with compact L1/SMEM lookup tables accelerating the 8-bit ($1\;\text{KB}$) and 12-bit ($16\;\text{KB}$) codebooks. Both the `MEB-E8-KV` Stage 2–3 decoder and our comparison TurboQuant-3b/4b baseline run on native Turing `sm_75` FP16-to-FP32 Tensor Cores (`mma.sync.aligned.m16n8k8`) with normalized $2^{10}$-residual Ozaki FP16-pair splitting to preserve FP32 numerical parity ($\le 7.15\times 10^{-7}$ max error, cosine $1.0000000$) using 128 threads (4 warps), zero register spills, and at most $32\;\text{KB}$ shared memory. Every kernel compiles standalone with zero PyTorch or ATen headers and is CUDA-graph safe.

Because **MEB-E8-KV** operates purely on cached key-value tensors, it composes directly with any weight precision from $1.4$-bit sub-2-bit codecs through Q4, FP8, and BF16. On DeepSeek MLA architectures, the compressed latent $c_t^{KV} \in \mathbb{R}^{512}$ forms 64 contiguous 8D $E_8$ groups (rotated via FWHT-512 or two FWHT-256 blocks) paired with the decoupled rotary key $k_t^R \in \mathbb{R}^{64}$ (8 groups), preserving linear query absorption while applying full-rank $E_8$ compression and MEB block pruning multiplicatively on top of MLA.

## 5. Experiments

### 5.1 Setup and Zero-Leakage Protocol

We evaluate attention fidelity on real activations extracted from two distinct Transformer architectures on an NVIDIA Tesla T4 (`sm_75`, $14.56\;\text{GiB}$ VRAM):

1. **Hybrid MoE (`Qwen4-35B-A3B`):** all 10 full-attention layers (`L03, L07, L11, L15, L19, L23, L27, L31, L35, L39`; $H_q=16$, $H_{\mathrm{kv}}=2$, GQA-$8\times$, $d=256$, $d_v=256$, peak extraction VRAM $7.552\;\text{GiB}$). Calibration and evaluation prompts span five domains (`code_python`, `math_aime`, `russian_prose`, `tech_english`, `multi_file_repo_qa`) with $S_{\mathrm{cal}}=2048$ and $S_{\mathrm{eval}}=2048$ tokens plus 16 real causal decode queries and 6 planted distant interior needles per layer. Automated corpus auditing confirms 0 shared 6-grams out of 1,345 unique evaluation 6-grams ($0.0000\%$ overlap).
2. **All-Attention Dense (`Qwen/Qwen2.5-7B-Instruct`):** all 28 dense full-attention layers (`L00..L27`; $H_q=28$, $H_{\mathrm{kv}}=4$, GQA-$7\times$, $d=128$, $d_v=128$, wall time $195.7\;\text{s}$, peak VRAM $8.29\;\text{GiB}$), evaluated on $S_{\mathrm{eval}}=2048$ held-out real multi-domain tokens with 8 causal decode queries per layer, plus an $S=8192$ real-prompt MEB sparsity probe on `L00` with no synthetic needle.

Note that **MEB-E8-KV** and TurboQuant are both 100% data-free and do not inspect $S_{\mathrm{cal}}$; the disjoint calibration split is used exclusively for the SVD baselines in Section 3.

We report post-gate attention-output SQNR (dB), SQNR efficiency (dB per all-in bit), attention-output cosine similarity, Softmax $\ell_1$ distance, logit RMSE, mean absolute logit bias, top-1 key agreement, distant Needle-in-a-Haystack (NIAH) top-1 recall, and exact realized MEB vs. dense Softmax $\ell_1$ error. All memory figures include every per-token scale and per-block metadata byte.

### 5.2 Attention Fidelity vs. Bit-Rate Pareto on Real 10-Layer `Qwen4-35B-A3B`

Table 3 summarizes 10-layer averages across all eight data-free codecs, and Figure 1 plots the resulting rate–distortion and Softmax $\ell_1$ Pareto frontiers. Table 4 and Figure 2 report the complete per-layer SQNR matrix across all 10 layers.

**Table 3:** 10-layer mean head-to-head comparison on real held-out `Qwen4-35B-A3B` activations (`L03–L39`, $0.0000\%$ 6-gram overlap). All-in bitrates include per-token scales, block means, and MEB headers. Lower is better for Softmax $\ell_1$, Logit RMSE, and Logit $|\text{Bias}|$.

| Codec (Data-Free) | All-In b/elem | 256K VRAM | 1M VRAM | Attn SQNR (min–max) | dB/bit | Attn Cos | Softmax $\ell_1 \downarrow$ | Logit RMSE $\downarrow$ | Mean Logit $\lvert\text{Bias}\rvert \downarrow$ | Distant NIAH |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TurboQuant-4bit (3b PQ+1b QJL) | 4.250 | 1.33 GiB | 5.31 GiB | 20.52 dB (15.9–24.1) | 4.83 | 0.99482 | 0.2765 | 0.3888 | 0.00666 | 100.0% |
| TurboQuant-3bit (2b PQ+1b QJL) | 3.250 | 1.02 GiB | 4.06 GiB | 14.62 dB (9.6–17.6) | 4.50 | 0.97966 | 0.4981 | 0.7245 | 0.02965 | 99.9% |
| `MEB-E8-KV-1.5b` (K1.25/V1.75) | 1.640 | 525.6 MiB | 2.05 GiB | 12.90 dB (7.0–16.8) | **7.87** | 0.96807 | 0.5612 | 0.7529 | 0.00591 | 100.0% |
| `MEB-E8-KV-2.0b` (K1.50/V2.50) | 2.143 | 685.6 MiB | 2.68 GiB | 15.90 dB (9.8–20.1) | 7.42 | 0.98394 | 0.4536 | 0.6112 | 0.00548 | 100.0% |
| **`MEB-E8-KV-2.0b-Sym`** (K2.0/V2.0) | 2.142 | 685.6 MiB | 2.68 GiB | **16.49 dB** (11.4–20.6) | 7.70 | 0.98643 | 0.3127 | 0.4126 | 0.00224 | 99.9% |
| *Abl.: `MEB-E8-2.0b+QJL`* (K1.5+1b/V1.5) | 2.175 | 695.6 MiB | 2.72 GiB | 12.54 dB (8.1–16.7) | 5.77 | 0.96686 | 0.5255 | 0.7017 | 0.00646 | 99.5% |
| `MEB-E8-KV-2.5b` (K2.00/V3.00) | 2.642 | 845.6 MiB | 3.30 GiB | 19.11 dB (11.8–23.0) | 7.23 | 0.99173 | 0.3127 | 0.4129 | 0.00366 | 100.0% |
| **`MEB-E8-KV-3.0b`** (K2.50/V3.50) | 3.143 | 1005.6 MiB | **3.93 GiB** | **22.36 dB** (16.2–25.8) | 7.12 | **0.99635** | **0.2161** | **0.2842** | **0.00223** | 99.9% |

![Figure 1: Rate-distortion and Softmax L1 versus 1M-token KV VRAM on real 10-layer Qwen4-35B-A3B](../assets/meb_e8_pareto_real_qwen4.png)
*Figure 1: Rate–distortion (left) and Softmax $\ell_1$ versus 1M-token KV VRAM (right) on real held-out 10-layer `Qwen4-35B-A3B` activations. `MEB-E8-KV` dominates TurboQuant across the entire bitrate range while avoiding the $5.19\text{–}7.36\;\text{dB}$ low-rank SVD ceiling.*

**Table 4:** Per-layer held-out attention-output SQNR (dB) across all 10 full-attention layers of `Qwen4-35B-A3B`. `MEB-E8-KV-3.0b` beats TurboQuant-4bit on 10/10 layers, and `MEB-E8-KV-2.0b-Sym` beats TurboQuant-3bit on 10/10 layers.

| Layer | TQ-4b | TQ-3b | E8-1.5b | E8-2.0b | E8-2.0-Sym | E8-2.0+QJL | E8-2.5b | E8-3.0b | $Q$-SVD $r=48$ | $\Delta(3.0\text{b}-\text{TQ4})$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `L03` | 18.50 | 12.93 | 11.20 | 14.31 | 14.25 | 10.25 | 17.74 | 20.95 | 2.44 | +2.45 |
| `L07` | 21.10 | 14.84 | 12.73 | 15.24 | 16.35 | 12.11 | 19.17 | 22.45 | 4.87 | +1.35 |
| `L11` | 21.84 | 16.46 | 15.24 | 18.42 | 18.26 | 14.26 | 21.19 | 24.93 | 6.13 | +3.09 |
| `L15` | 23.07 | 17.64 | 16.77 | 18.90 | 19.63 | 15.72 | 22.98 | 25.76 | 7.05 | +2.69 |
| `L19` | 24.08 | 17.64 | 16.18 | 20.09 | 20.57 | 16.71 | 22.84 | 25.72 | 8.39 | +1.64 |
| `L23` | 22.44 | 15.82 | 14.45 | 17.48 | 18.46 | 13.96 | 21.29 | 23.68 | 5.86 | +1.24 |
| `L27` | 18.28 | 13.89 | 11.35 | 14.82 | 15.25 | 11.12 | 17.64 | 20.94 | 4.19 | +2.66 |
| `L31` | 19.78 | 12.47 | 11.79 | 14.94 | 15.13 | 11.32 | 17.69 | 20.71 | 4.26 | +0.93 |
| `L35` | 15.87 | 9.64 | 6.95 | 9.85 | 11.41 | 8.09 | 11.75 | 16.22 | 2.65 | +0.35 |
| `L39` | 20.24 | 14.88 | 12.36 | 14.99 | 15.58 | 11.90 | 18.81 | 22.26 | 6.11 | +2.02 |
| **Mean** | **20.52** | **14.62** | **12.90** | **15.90** | **16.49** | **12.54** | **19.11** | **22.36** | **5.19** | **+1.84 (10/10)** |

![Figure 2: Per-layer SQNR across all 10 real Qwen4-35B-A3B Full-Attention layers](../assets/meb_e8_per_layer_qwen4.png)
*Figure 2: Per-layer attention-output SQNR (left) and per-layer gain over TurboQuant (right) across all 10 full-attention layers of `Qwen4-35B-A3B`. Margins are strictly positive on 10/10 layers for both `MEB-E8-KV-3.0b` vs. TurboQuant-4bit and `MEB-E8-KV-2.0b-Sym` vs. TurboQuant-3bit.*

Table 3 yields three controlled ablations. First, isolating zero-bit radial key scaling against 1-bit QJL at matched bitrate, `MEB-E8-KV-2.0b-Sym` ($2.142\;\text{b/elem}$) outperforms `MEB-E8-2.0b+QJL` ($2.175\;\text{b/elem}$) by $+3.95\;\text{dB}$ ($16.49$ vs. $12.54\;\text{dB}$), reduces Softmax $\ell_1$ by $40.5\%$ ($0.3127$ vs. $0.5255$), and lowers mean absolute logit bias by $2.9\times$ ($0.00224$ vs. $0.00646$), empirically confirming Proposition 1. Second, replacing 1D scalar quantization plus QJL with $E_8$ lattice quantization plus radial scaling lifts overall efficiency from $4.50\text{–}4.83\;\text{dB/bit}$ (TurboQuant) to $7.12\text{–}7.87\;\text{dB/bit}$. Specifically, `MEB-E8-KV-3.0b` ($3.143\;\text{b/elem}$, $3.93\;\text{GiB}$ at 1M) beats TurboQuant-4bit ($4.250\;\text{b/elem}$, $5.31\;\text{GiB}$) by $+1.84\;\text{dB}$ and $-21.8\%$ Softmax $\ell_1$ while using $1.35\times$ less VRAM than TurboQuant-4bit (and less VRAM than TurboQuant-3bit at $4.06\;\text{GiB}$). Similarly, `MEB-E8-KV-2.0b-Sym` ($2.142\;\text{b/elem}$, $2.68\;\text{GiB}$ at 1M) beats TurboQuant-3bit ($3.250\;\text{b/elem}$, $4.06\;\text{GiB}$) by $+1.87\;\text{dB}$ and $-37.2\%$ Softmax $\ell_1$ at $1.52\times$ less VRAM ($1.98\times$ less than TurboQuant-4bit), while lifting top-1 key agreement from $54.38\%$ to $67.97\%$.

Third, comparing symmetric versus value-heavy allocation at $2.142\;\text{b/elem}$ shows an interaction with real multi-key attention. On synthetic single-needle queries where softmax concentrates near $100\%$ mass on one key, shifting $0.5\;\text{b/elem}$ from $K$ to $V$ improves value fidelity. On real held-out causal queries, where attention distributes mass across multiple keys, `MEB-E8-KV-2.0b-Sym` ($K=2.0, V=2.0$) outperforms value-heavy `MEB-E8-KV-2.0b` ($K=1.50, V=2.50$) by $+0.59\;\text{dB}$ ($16.49$ vs. $15.90\;\text{dB}$), cutting logit RMSE by $32.5\%$ ($0.4126$ vs. $0.6112$) and Softmax $\ell_1$ by $31.1\%$ ($0.3127$ vs. $0.4536$). Once key rate reaches $2.0\;\text{b/elem}$ and stabilizes softmax routing, investing extra budget into values yields consistent gains: moving from $K2.0/V2.0$ to $K2.0/V3.0$ (`MEB-E8-KV-2.5b`) preserves identical Softmax $\ell_1$ ($0.3127$) while adding $+2.62\;\text{dB}$ ($19.11\;\text{dB}$), and $K2.5/V3.5$ (`MEB-E8-KV-3.0b`) reaches $22.36\;\text{dB}$.

### 5.3 Cross-Architecture Generalization on 28-Layer Dense `Qwen/Qwen2.5-7B-Instruct`

To test whether **MEB-E8-KV** generalizes beyond hybrid MoE architectures with $d=256$ partial-RoPE heads, we evaluate all 28/28 dense full-attention layers (`L00..L27`) of `Qwen/Qwen2.5-7B-Instruct` ($H_q=28$, $H_{\mathrm{kv}}=4$, GQA-$7\times$, $d=128$) on Tesla T4 ($S=2048$ held-out real multi-domain tokens, 8 causal queries/layer, 100% data-free, $195.7\;\text{s}$ wall time, $8.29\;\text{GiB}$ peak VRAM). Table 5 summarizes the 28-layer mean metrics, Figure 3 plots both the rate–distortion frontier and per-layer profile, and Table 6 lists all 28 layers individually.

**Table 5:** All-28-layer mean head-to-head comparison on real dense `Qwen/Qwen2.5-7B-Instruct` (`L00–L27`, $H_q=28, H_{\mathrm{kv}}=4, d=128$, $S=2048$, 100% data-free). Bitrates follow the standard evaluation suite accounting ($+0.143$ vs. $+0.250\;\text{b/elem}$ metadata); under exact $d=128$ wire packing (Table 13), `MEB-E8-KV` metadata ($0.207\;\text{b/elem}$) widens its bitrate margin over TurboQuant ($0.500\;\text{b/elem}$) further.

| Codec (100% Data-Free) | All-In b/elem | Attn SQNR (min–max) | dB/bit | Attn Cos | Softmax $\ell_1 \downarrow$ | Layer Wins |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| TurboQuant-4bit (3b PQ+1b QJL) | 4.250 | 9.74 dB (-5.65–13.47) | 2.29 | 0.91524 | 0.5006 | baseline |
| TurboQuant-3bit (2b PQ+1b QJL) | 3.250 | 3.78 dB (-7.39–7.26) | 1.16 | 0.80958 | 0.8510 | baseline |
| `MEB-E8-KV-1.5b` (K1.25/V1.75) | 1.639 | 4.41 dB (-0.11–6.88) | 2.69 | 0.82336 | 0.6847 | 14/28 > TQ3 |
| `MEB-E8-KV-2.0b` (K1.50/V2.50) | 2.142 | 7.00 dB (1.51–9.64) | 3.27 | 0.88689 | 0.5513 | 26/28 > TQ3 |
| **`MEB-E8-KV-2.0b-Sym`** (K2.00/V2.00) | 2.142 | **8.60 dB** (4.40–10.82) | 4.01 | **0.91560** | **0.3732** | **28/28 > TQ3** |
| `MEB-E8-KV-2.5b` (K2.00/V3.00) | 2.642 | **10.54 dB** (7.24–13.51) | 3.99 | 0.94387 | 0.3732 | 14/28 > TQ4 |
| **`MEB-E8-KV-3.0b`** (K2.50/V3.50) | 3.143 | **13.85 dB** (9.62–16.56) | **4.41** | **0.97292** | **0.2564** | **27/28 > TQ4** |

![Figure 3: Cross-architecture rate-distortion frontier and 28-layer SQNR on real dense Qwen2.5-7B-Instruct](../assets/meb_e8_dense28l_qwen25.png)
*Figure 3: Rate–distortion frontier (left) and per-layer SQNR across all 28 dense full-attention layers (`L00–L27`, right) of `Qwen/Qwen2.5-7B-Instruct` ($d=128$, GQA-$7\times$). `MEB-E8-KV-3.0b` beats TurboQuant-4bit on 27/28 layers ($+4.11\;\text{dB}$ mean; $+19.12\;\text{dB}$ on `L00`, $+3.55\;\text{dB}$ across `L01–L27`), and `MEB-E8-KV-2.0b-Sym` sweeps 28/28 layers over TurboQuant-3bit.*

**Table 6:** Complete per-layer held-out attention-output SQNR (dB) across all 28 dense full-attention layers (`L00–L27`) of `Qwen/Qwen2.5-7B-Instruct`. `MEB-E8-KV-3.0b` beats TurboQuant-4bit on 27/28 layers (only `L24` trails at $9.62$ vs. $11.43\;\text{dB}$), and `MEB-E8-KV-2.0b-Sym` beats TurboQuant-3bit on 28/28 layers.

| Layer | TQ-4b | TQ-3b | E8-1.5b | E8-2.0b | E8-2.0b-Sym | E8-2.5b | E8-3.0b | $\Delta(3.0\text{b}-\text{TQ4})$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `L00` | -5.65 | -7.39 | 4.48 | 7.43 | 9.03 | 11.34 | 13.47 | +19.12 |
| `L01` | 5.90 | -0.01 | 5.05 | 8.65 | 9.55 | 12.03 | 16.14 | +10.23 |
| `L02` | 10.31 | 3.43 | 6.88 | 9.64 | 10.50 | 13.51 | 16.56 | +6.24 |
| `L03` | 3.65 | 0.13 | 5.61 | 7.31 | 9.41 | 11.56 | 15.01 | +11.36 |
| `L04` | 7.03 | 1.79 | 0.57 | 2.58 | 4.40 | 7.40 | 11.39 | +4.35 |
| `L05` | 12.88 | 4.36 | 3.90 | 7.63 | 8.50 | 11.28 | 14.16 | +1.28 |
| `L06` | 8.06 | 2.72 | -0.11 | 1.51 | 6.13 | 8.27 | 11.00 | +2.94 |
| `L07` | 9.07 | 6.06 | 4.77 | 7.61 | 9.01 | 11.81 | 12.41 | +3.34 |
| `L08` | 8.52 | 3.82 | 2.20 | 5.58 | 6.38 | 8.34 | 13.20 | +4.68 |
| `L09` | 11.98 | 5.31 | 6.85 | 9.49 | 10.82 | 12.19 | 15.66 | +3.68 |
| `L10` | 9.29 | 2.00 | 3.52 | 5.60 | 7.11 | 8.62 | 14.10 | +4.81 |
| `L11` | 10.45 | 2.85 | 0.94 | 4.98 | 6.15 | 7.24 | 13.09 | +2.65 |
| `L12` | 10.06 | 3.58 | 4.06 | 6.85 | 8.73 | 10.12 | 12.60 | +2.55 |
| `L13` | 9.61 | 3.86 | 5.11 | 9.00 | 9.67 | 10.70 | 14.75 | +5.14 |
| `L14` | 13.47 | 6.49 | 5.67 | 6.97 | 10.01 | 11.18 | 15.54 | +2.06 |
| `L15` | 10.63 | 4.19 | 4.79 | 7.17 | 9.40 | 11.29 | 13.66 | +3.03 |
| `L16` | 11.55 | 6.31 | 5.64 | 8.84 | 10.33 | 11.15 | 15.51 | +3.96 |
| `L17` | 12.88 | 7.26 | 4.94 | 7.97 | 9.74 | 11.39 | 15.56 | +2.68 |
| `L18` | 10.17 | 2.77 | 2.13 | 6.86 | 6.60 | 7.76 | 11.54 | +1.36 |
| `L19` | 10.19 | 6.10 | 5.71 | 7.52 | 9.03 | 10.53 | 11.91 | +1.72 |
| `L20` | 10.69 | 4.73 | 5.77 | 7.86 | 8.50 | 10.00 | 13.41 | +2.73 |
| `L21` | 11.93 | 3.98 | 4.44 | 5.22 | 9.05 | 11.20 | 14.33 | +2.39 |
| `L22` | 11.90 | 7.15 | 6.55 | 8.27 | 9.81 | 11.63 | 15.21 | +3.31 |
| `L23` | 12.37 | 4.74 | 4.72 | 7.70 | 8.62 | 10.99 | 15.15 | +2.78 |
| `L24` | 11.43 | 4.68 | 1.87 | 3.62 | 5.34 | 7.98 | 9.62 | -1.81 |
| `L25` | 11.02 | 5.20 | 6.77 | 8.85 | 10.51 | 12.85 | 15.53 | +4.52 |
| `L26` | 12.64 | 4.16 | 4.39 | 6.63 | 8.76 | 11.56 | 14.13 | +1.49 |
| `L27` | 10.62 | 5.45 | 6.28 | 8.76 | 9.67 | 11.14 | 13.07 | +2.45 |
| **Mean** | **9.74** | **3.78** | **4.41** | **7.00** | **8.60** | **10.54** | **13.85** | **+4.11 (27/28)** |

Tables 5 and 6 show that **MEB-E8-KV** widens its relative advantage on dense $d=128$ attention compared to `Qwen4-35B-A3B`. Five observations stand out:

1. **`MEB-E8-KV-3.0b` vs. TurboQuant-4bit:** At $3.143\;\text{b/elem}$ (less VRAM than TurboQuant-3bit at $3.250\;\text{b/elem}$ and $1.35\times$ less than TurboQuant-4bit at $4.250\;\text{b/elem}$), `MEB-E8-KV-3.0b` achieves $13.85\;\text{dB}$ versus $9.74\;\text{dB}$ for TurboQuant-4bit ($+4.11\;\text{dB}$ mean gain), wins 27/28 layers, lifts bit efficiency from $2.29$ to $4.41\;\text{dB/bit}$, and cuts Softmax $\ell_1$ by $48.8\%$ ($0.2564$ vs. $0.5006$). The sole trailing layer is `L24` ($9.62$ vs. $11.43\;\text{dB}$), where `MEB-E8-KV-3.0b` still lowers Softmax $\ell_1$ ($0.2584$ vs. $0.2647$).
2. **Online block-mean centering prevents `L00` collapse:** In dense layer `L00`, keys exhibit a strong non-zero channel mean. Because TurboQuant applies an uncentered rotation and zero-mean scalar codebook, `TurboQuant-4bit` collapses to $-5.65\;\text{dB}$ (cosine $0.3460$, Softmax $\ell_1$ $1.7708$) and `TurboQuant-3bit` collapses to $-7.39\;\text{dB}$ (cosine $0.2234$, Softmax $\ell_1$ $1.8843$). Block-mean-centered `MEB-E8-KV-3.0b` achieves $+13.47\;\text{dB}$ (cosine $0.9258$, Softmax $\ell_1$ $0.2691$), a $+19.12\;\text{dB}$ margin. Even excluding `L00`, `MEB-E8-KV-3.0b` still beats TurboQuant-4bit across `L01–L27` by $+3.55\;\text{dB}$ ($13.86$ vs. $10.31\;\text{dB}$, Softmax $\ell_1$ $0.2560$ vs. $0.4535$).
3. **`MEB-E8-KV-2.5b` beats TurboQuant-4bit at $1.61\times$ smaller cache:** At $2.642\;\text{b/elem}$, `MEB-E8-KV-2.5b` reaches $10.54\;\text{dB}$ ($+0.80\;\text{dB}$ over TurboQuant-4bit, winning 14/28 layers and lowering Softmax $\ell_1$ to $0.3732$).
4. **`MEB-E8-KV-2.0b-Sym` at half the bitrate of TurboQuant-4bit:** At $2.142\;\text{b/elem}$, `MEB-E8-KV-2.0b-Sym` reaches $8.60\;\text{dB}$, sweeping 28/28 layers over TurboQuant-3bit ($3.78\;\text{dB}$, $+4.82\;\text{dB}$; $+4.39\;\text{dB}$ across `L01–L27`), exceeding TurboQuant-4bit output cosine ($0.91560$ vs. $0.91524$), and lowering Softmax $\ell_1$ by $25.4\%$ below TurboQuant-4bit ($0.3732$ vs. $0.5006$). Confirming the `Qwen4-35B-A3B` allocation finding, symmetric `K2.00/V2.00` beats value-heavy `K1.50/V2.50` (`7.00 dB`) by $+1.60\;\text{dB}$ on 27/28 layers.
5. **Sub-2-bit floor (`MEB-E8-KV-1.5b`):** At $1.639\;\text{b/elem}$ (half the bitrate of TurboQuant-3bit), `MEB-E8-KV-1.5b` achieves $4.41\;\text{dB}$, beating TurboQuant-3bit ($3.78\;\text{dB}$) on mean SQNR and 14/28 layers.

#### End-to-End 28-Layer Autoregressive Decode and Real-Prompt $S=8\text{K}\text{–}32\text{K}$ MEB Sparsity

To evaluate multi-step error propagation across all 28 layers, we compressed the entire prompt KV cache (`512`+ tokens across `28/28` layers) on Tesla T4 and executed 48-step greedy autoregressive decoding across four real prompts (dynamic programming code, modular arithmetic, systems QA, and Russian engineering prose) against exact FP16 `DynamicCache`. To isolate whether TurboQuant's `L00` failure is solely responsible for end-to-end collapse, we also included a control (`TurboQuant-4bit + FP16 L00`, $4.67\;\text{b/elem}$) that keeps layer `L00` uncompressed in FP16.

**Table 6b:** Live 28-layer end-to-end autoregressive greedy decode parity on `Qwen/Qwen2.5-7B-Instruct` (4 prompts $\times$ 48 steps, all 28 layers quantized except the `FP16 L00` control).

| Codec (100% Data-Free) | All-In b/elem | Teacher-Forced Top-1 vs. FP16 | Mean Free-Running Exact Prefix | Mean Full-Vocab Logit Cosine |
| :--- | :---: | :---: | :---: | :---: |
| TurboQuant-4bit (all 28L, uncentered) | 4.25 | 0.5% | 0.0 / 47 | 0.17958 |
| TurboQuant-3bit (all 28L, uncentered) | 3.25 | 4.3% | 0.0 / 47 | 0.26167 |
| TurboQuant-4bit + FP16 `L00` (control) | 4.67 | 92.5% | 18.5 / 47 | 0.89685 |
| **`MEB-E8-KV-2.0b-Sym`** (all 28L) | **2.14** | **93.1%** | **19.5 / 47** | **0.97984** |
| **`MEB-E8-KV-3.0b`** (all 28L) | **3.14** | **97.3%** | **24.0 / 47** | **0.99636** |

Table 6b confirms two results. First, uncentered TurboQuant collapses end-to-end ($0.5\%$ Top-1 for 4-bit, $4.3\%$ for 3-bit) specifically because `L00` ($-5.65\;\text{dB}$) corrupts the residual stream; keeping `L00` in FP16 immediately rescues TurboQuant-4bit to $92.5\%$ Top-1 agreement and $0.89685$ logit cosine. Second, even against this `FP16 L00` control ($4.67\;\text{b/elem}$), `MEB-E8-KV-2.0b-Sym` compresses all 28 layers at $2.18\times$ lower bitrate ($2.14\;\text{b/elem}$) while beating it on Top-1 agreement ($93.1\%$ vs. $92.5\%$), free-running exact prefix ($19.5$ vs. $18.5$ tokens), and full-vocab logit cosine ($0.97984$ vs. $0.89685$), and `MEB-E8-KV-3.0b` ($3.14\;\text{b/elem}$) reaches $97.3\%$ Top-1 agreement, $24.0/47$ exact prefix match, and $0.99636$ logit cosine.

We also ran a chunked-prefill real-prompt Mode-A MEB sparsity sweep (no synthetic needles) across 8 spread layers (`L00, L03, L07, L11, L15, L19, L23, L27`) of `Qwen/Qwen2.5-7B-Instruct` at $S = 8{,}192$, $16{,}384$, and $32{,}768$ tokens under $\varepsilon \in \{10^{-4}, 10^{-3}, 10^{-2}\}$. Across all three context lengths and all 8 full-RoPE $d=128$ layers, Theorem 1 safely triggered automatic dense fallback ($0.0\%$ block skip, worst realized $\|p_{\mathrm{meb}} - p_{\mathrm{dense}}\|_1 = 3.95 \times 10^{-16} \le \varepsilon$). Section 5.6 analyzes the geometric root cause across nine deterministic bound variants and evaluates our v1.1 Mode-B zero-extra-byte budgeted Top-K `MEB-Mean` gate at $S=16{,}384$ across all 28 layers live.

### 5.4 Long-Context Needle-in-a-Haystack (256K and 1M) and Certified MEB Audits

In the $S_{\mathrm{eval}}=2048$ `Qwen4-35B-A3B` extraction run, there are only 16 blocks of 128 tokens, of which 3 blocks (sink, tail, and $b^*$) are always pinned. With 13 unpinned blocks and a strict $\varepsilon=10^{-4}$ certificate, MEB conservatively triggers its automatic dense fallback across all 10 layers ($0.0\%$ skip, exact $0.0$ MEB-vs-dense $\ell_1$ error).

To validate long-context pruning and numerical exactness directly in compiled `sm_75` Tensor-Core CUDA on Tesla T4, we run two verification stages. In Stage 1 (numerical parity at $S=4096$ for all five CUDA `MEB-E8-KV` tiers, including the symmetric champion `meb_e8_2p0b_sym` (K16/V16), and $S=1024$ for TurboQuant-3b/4b), all 7/7 compiled kernels match the FP32 reference with cosine similarity $1.0000000$ and maximum absolute error at most $7.15 \times 10^{-7}$ ($4.77 \times 10^{-7}$ for `2.0b`, `2.0b-Sym`, and `2.5b`; $5.96 \times 10^{-7}$ for `1.5b`; $1.64 \times 10^{-7}$ for TurboQuant-3b and $1.45 \times 10^{-7}$ for TurboQuant-4b). On sharp queries, Stage 1 prunes $90.62\%$ of blocks with $100.0\%$ NIAH recall and realized Softmax $\ell_1 \le 1.47 \times 10^{-8}$ ($6.85 \times 10^{-9}$ for `2.0b-Sym`) $\ll 10^{-4}$; on diffuse queries, 2/2 diffuse test heads trigger automatic dense fallback.

**Table 7:** Stage-2 live compiled `sm_75` CUDA distant interior needle audits on Tesla T4 (`MEB-E8-KV-2.0b`, 16 query heads, needles placed in unpinned interior blocks at 15%, 50%, and 85% depth). Every audit passes Theorem 1 ($\ell_1 \le 10^{-4}$) by over two orders of magnitude.

| Context | Depth | Needle Pos | Block | MEB Skip | Survived | NIAH Top-1 | Max Softmax $\ell_1$ | Max Out Diff |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 256K | 15% | 39,337 | 307 | 99.85% | 16/16 | 100.0% | $1.64\times 10^{-7}$ | $0.00$ |
| 256K | 50% | 131,113 | 1024 | 99.85% | 16/16 | 100.0% | $1.64\times 10^{-7}$ | $0.00$ |
| 256K | 85% | 222,889 | 1741 | 99.85% | 16/16 | 100.0% | $1.64\times 10^{-7}$ | $7.15\times 10^{-7}$ |
| 1M | 15% | 157,353 | 1229 | 99.96% | 16/16 | 100.0% | $6.57\times 10^{-7}$ | $1.67\times 10^{-6}$ |
| 1M | 50% | 524,329 | 4096 | 99.96% | 16/16 | 100.0% | $6.57\times 10^{-7}$ | $1.67\times 10^{-6}$ |
| 1M | 85% | 891,305 | 6963 | 99.96% | 16/16 | 100.0% | $6.57\times 10^{-7}$ | $1.43\times 10^{-6}$ |

Table 7 reports Stage-2 live 256K and 1M audits where needles are placed inside unpinned interior blocks at 15%, 50%, and 85% depth. Across all 6 audits and all 16 query heads, the needle block survives pruning 16/16 times, top-1 recall is $100.0\%$, MEB skips $99.85\%$ of blocks at 256K and $99.96\%$ at 1M, and realized Softmax $\ell_1$ remains at most $6.57 \times 10^{-7}$ (over $150\times$ below the $10^{-4}$ bound), with CUDA MEB-vs-dense output cosine similarity $1.000000$.

### 5.5 Real-Silicon Tesla T4 Tensor-Core CUDA Latency and MEB-Skip Sensitivity

We benchmark standalone compiled Tensor-Core CUDA kernels (`nvcc -O3 -std=c++17 -arch=sm_75`, $13.04\;\text{s}$ build time, zero PyTorch headers, $174.23\;\text{s}$ total suite wall time) on a Tesla T4 ($14.562\;\text{GiB}$ VRAM) across 10 full-attention layers ($H_q=16$, $H_{\mathrm{kv}}=2$, $d=256$) from 1K to 1M tokens. A streaming read microbenchmark on the same device measures a physical GDDR6 read roofline of $240.72\;\text{GB/s}$.

**Table 8:** Real compiled `sm_75` Tensor-Core CUDA 10-layer decode latency (ms, batch $B=1$) on Tesla T4 ($240.72\;\text{GB/s}$ measured GDDR6 roofline). Ideal TQ4 Floor is the zero-compute physical bandwidth limit ($544\;\text{B/tok/L}$ at $240.72\;\text{GB/s}$). `E8-2.5b-Rad2` Sparse runs in $1.522 / 3.540 / 3.936 / 2.851 / 4.226 / 6.355\;\text{ms}$ from 1K to 1M.

| Context ($B=1$) | TQ4 Dense (ms / GB/s) | TQ3 Dense (ms / GB/s) | Ideal TQ4 Floor (ms) | E8-2.0b Sparse (ms / Skip%) | E8-2.0b-Sym Sparse (ms) | E8-1.5b Sparse (ms) | 2.0b vs. TQ4 (CUDA / Floor) | 2.0b-Sym vs. TQ4 (CUDA / Floor) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1K | 0.500 (11) | 0.497 (9) | 0.023 | 1.395 (0.0%) | 1.567 | 1.211 | $0.36\times$ / $0.02\times$ | $0.32\times$ / $0.01\times$ |
| 32K | 3.106 (57) | 2.251 (61) | 0.741 | 3.402 (97.7%) | 3.527 | 2.519 | $0.91\times$ / $0.22\times$ | $0.88\times$ / $0.21\times$ |
| 128K | 15.313 (47) | 14.354 (38) | 2.962 | 2.462 (98.2%) | 3.149 | 2.929 | $6.22\times$ / $1.20\times$ | $4.86\times$ / $0.94\times$ |
| 256K | 29.680 (48) | 27.378 (40) | 5.924 | **2.620** (98.3%) | **2.843** | 2.372 | **$11.33\times$ / $2.26\times$** | **$10.44\times$ / $2.08\times$** |
| 512K | 59.427 (48) | 54.556 (40) | 11.848 | **3.830** (98.4%) | **4.128** | 3.379 | **$15.52\times$ / $3.09\times$** | **$14.40\times$ / $2.87\times$** |
| 1M | 117.484 (49) | 109.298 (40) | 23.697 | **5.807** (98.4%) | **6.107** | 5.149 | **$20.23\times$ / $4.08\times$** | **$19.24\times$ / $3.88\times$** |

![Figure 4: Real-silicon Tesla T4 sm_75 Tensor-Core CUDA 1K to 1M latency and MEB-skip sensitivity](../assets/meb_e8_cuda_1m_t4.png)
*Figure 4: Real compiled `sm_75` Tensor-Core CUDA 10-layer latency from 1K to 1M tokens on Tesla T4 (left) and controlled MEB-skip sensitivity across 0%–95% block skip rates (right). At 256K–1M, `MEB-E8-KV-2.0b` and `2.0b-Sym` Sparse run $2.08\times\text{–}4.08\times$ faster than the zero-compute $240.72\;\text{GB/s}$ GDDR6 floor of TurboQuant-4bit.*

**Table 9:** Explicit Stage-1 Gate, Stage-2/3 Decode, and Reduce kernel breakdown alongside Dense 0%-skip latency on Tesla T4 (10 layers, $B=1$). Total Sparse includes $\approx 0.36\text{–}0.70\;\text{ms}$ of 10-layer host dispatch overhead across the three launches per layer.

| Tier (Wire Bits) | Context | Stage-1 Gate (ms / GB/s) | Stage-2/3 Decode (ms) | Reduce (ms) | Total Sparse (ms / Skip%) | Dense 0%-Skip (ms / GB/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `E8-1.5b` (K10/V14) | 256K | 1.135 (14) | 0.752 | 0.113 | 2.372 (98.3%) | 34.261 (16) |
| `E8-1.5b` (K10/V14) | 1M | 2.413 (27) | 2.189 | 0.118 | 5.149 (98.4%) | 125.127 (18) |
| `E8-2.0b` (K12/V20) | 256K | 1.372 (12) | 0.785 | 0.104 | **2.620** (98.3%) | 40.483 (18) |
| `E8-2.0b` (K12/V20) | 1M | 2.572 (25) | 2.421 | 0.116 | **5.807** (98.4%) | 150.885 (19) |
| `E8-2.0b-Sym` (K16/V16) | 256K | 1.385 (12) | 0.932 | 0.109 | **2.843** (98.3%) | 48.245 (15) |
| `E8-2.0b-Sym` (K16/V16) | 1M | 2.628 (25) | 2.893 | 0.123 | **6.107** (98.4%) | 186.399 (15) |
| `E8-2.5b-Rad2` (K14/V26) | 256K | 1.403 (12) | 0.893 | 0.126 | 2.851 (98.3%) | 49.181 (18) |
| `E8-2.5b-Rad2` (K14/V26) | 1M | 2.813 (23) | 2.856 | 0.131 | 6.355 (98.4%) | 185.750 (19) |

**Table 10:** Controlled real-silicon MEB-skip sensitivity on Tesla T4 (10 layers, $B=1$, full Stage 1 + Stage 2/3 + Reduce CUDA time in ms). At 0% skip (Dense), Tensor-Core TQ4 is $1.28\times$ faster than `E8-2.0b` ($1.59\times$ faster than `2.0b-Sym`) at 1M; once MEB skips $\ge 50\%$ of blocks, `MEB-E8-KV` dominates, crossing below the ideal $240.72\;\text{GB/s}$ TQ4 GDDR6 floor ($23.697\;\text{ms}$) by 90% skip.

| Context | E8-2.0b Dense (0% skip) | 2.0b 80% Skip (ms) | 2.0b 90% Skip (ms) | 2.0b 95% Skip (ms) | 2.0b-Sym Dense (0% skip) | 2.0b-Sym 90% / 95% Skip (ms) | TQ4 Dense (ms) | 2.0b 90% / 95% vs. TQ4 CUDA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 32K | 6.064 | 2.595 | 1.818 | 1.570 | 8.830 | 1.935 / 1.606 | 3.106 | $1.71\times$ / $1.98\times$ |
| 128K | 22.448 | 5.070 | 3.864 | 2.690 | 25.386 | 4.468 / 2.929 | 15.313 | $3.96\times$ / $5.69\times$ |
| 256K | 40.483 | 9.892 | 6.175 | 4.052 | 48.245 | 6.978 / 4.549 | 29.680 | $4.81\times$ / $7.33\times$ |
| 512K | 77.100 | 19.405 | 10.654 | 6.689 | 94.007 | 12.342 / 7.427 | 59.427 | $5.58\times$ / $8.88\times$ |
| 1M | 150.885 | 36.358 | 19.808 | 11.576 | 186.399 | 23.390 / 13.519 | 117.484 | $5.93\times$ / $10.15\times$ |

Tables 8–10 and Figure 4 present the live `sm_75` Tensor-Core measurements. Tensor-Core `mma.m16n8k8` acceleration cuts TurboQuant-4bit dense latency by $2.9\times$ relative to a scalar baseline, reaching $117.484\;\text{ms}$ at 1M ($48.55\;\text{GB/s}$, $20.2\%$ of the $240.72\;\text{GB/s}$ GDDR6 roofline; $46.56\text{–}48.55\;\text{GB/s}$ across 128K–1M) and $109.298\;\text{ms}$ for TurboQuant-3bit ($39.91\;\text{GB/s}$).

The hardware measurements separate two regimes. First, at 0% skip (Dense fallback, Table 9), Tensor-Core TurboQuant-4bit ($117.484\;\text{ms}$ at 1M, $48.55\;\text{GB/s}$) is $1.28\times$ faster than `MEB-E8-KV-2.0b` Dense ($150.885\;\text{ms}$, $19.06\;\text{GB/s}$) and $1.59\times$ faster than `MEB-E8-KV-2.0b-Sym` Dense ($186.399\;\text{ms}$, $15.43\;\text{GB/s}$; `2.5b-Rad2` Dense is $185.750\;\text{ms}$, $19.10\;\text{GB/s}$). Register-level $E_8$ Voronoi decoding ($r \in \{3..7\}$) carries higher per-element integer and FP32 ALU cost on `sm_75` than 1D table lookup, even though `MEB-E8-KV` retains $1.98\times\text{–}2.59\times$ lower VRAM and a $1.98\times$ lower physical GDDR6 floor ($11.948\;\text{ms}$ vs. $23.697\;\text{ms}$ dense floor at 1M).

Second, as soon as MEB skips at least 50% of blocks (the linear latency crossover occurs near 25%–40% skip, aligned with Stage 1's 60% active-block dense fallback threshold), `MEB-E8-KV` dominates on both latency and memory. At 1M tokens, controlled skip sweeps (Table 10) deliver $3.23\times$ speedup over Tensor-Core TQ4 at 80% skip ($36.358\;\text{ms}$), $5.93\times$ at 90% skip ($19.808\;\text{ms}$), and $10.15\times$ at 95% skip ($11.576\;\text{ms}$) for `2.0b`, and $2.71\times$ ($43.330\;\text{ms}$), $5.02\times$ ($23.390\;\text{ms}$), and $8.69\times$ ($13.519\;\text{ms}$) for `2.0b-Sym` (`2.5b-Rad2`: $44.739 / 25.087 / 13.873\;\text{ms}$). Under live $98.3\%\text{–}98.4\%$ sparsity (Table 8), `MEB-E8-KV-2.0b` decodes 256K, 512K, and 1M tokens in $2.620\;\text{ms}$, $3.830\;\text{ms}$, and $5.807\;\text{ms}$ ($11.33\times$, $15.52\times$, and $20.23\times$ faster than Tensor-Core TQ4), while `2.0b-Sym` finishes in $2.843\;\text{ms}$, $4.128\;\text{ms}$, and $6.107\;\text{ms}$ ($10.44\times$, $14.40\times$, and $19.24\times$) and `1.5b` reaches $2.372\;\text{ms}$, $3.379\;\text{ms}$, and $5.149\;\text{ms}$. Table 9 breaks down `2.0b` sparse latency into Stage-1 Gate ($1.372\;\text{ms}$ at 256K, $2.572\;\text{ms}$ at 1M), Stage-2/3 Decode ($0.785\;\text{ms}$, $2.421\;\text{ms}$), and Reduce ($0.104\;\text{ms}$, $0.116\;\text{ms}$). At batch $B=4$, `MEB-E8-KV-2.0b` Sparse executes in $5.328\;\text{ms}$ (256K) and $14.993\;\text{ms}$ (1M) versus $107.317\;\text{ms}$ ($13.29\;\text{GB/s}$) and $418.213\;\text{ms}$ ($13.64\;\text{GB/s}$) for Tensor-Core TQ4 Dense ($20.14\times$ and $27.89\times$; `2.0b-Sym`: $5.909\;\text{ms}$ and $17.826\;\text{ms}$, $18.16\times$ and $23.46\times$; `1.5b`: $4.512\;\text{ms}$ and $13.198\;\text{ms}$).

Comparing against an ideal zero-compute TurboQuant-4bit kernel running at 100% of T4's measured $240.72\;\text{GB/s}$ GDDR6 roofline ($5.924\;\text{ms}$ at 256K, $11.848\;\text{ms}$ at 512K, $23.697\;\text{ms}$ at 1M) provides a hardware-invariant lower bound independent of dense-kernel engineering. Measured `MEB-E8-KV-2.0b` Sparse runs $2.26\times$, $3.09\times$, and $4.08\times$ faster than this physical TQ4 floor ($2.08\times$, $2.87\times$, and $3.88\times$ for `2.0b-Sym`), and $1.73\times$, $2.37\times$, and $3.12\times$ faster than the ideal $240.72\;\text{GB/s}$ floor of TurboQuant-3bit ($4.530 / 9.060 / 18.121\;\text{ms}$). Even at 90% controlled skip, both `2.0b` ($19.808\;\text{ms}$) and `2.0b-Sym` ($23.390\;\text{ms}$) already run below the $23.697\;\text{ms}$ physical GDDR6 floor of TurboQuant-4bit at 1M.

### 5.6 v1.1 Dual-Mode Gate on Full-RoPE 16K Contexts: Deterministic Bound Limits and Zero-Extra-Byte Top-K

To understand why Mode-A certified MEB falls back to exact dense execution on full-RoPE dense models at $S=16{,}384$, we systematically tested three classes of alternative gates on `Qwen/Qwen2.5-7B-Instruct` (`L00, L07, L14, L21, L27`, $d=128$, $S=16{,}384$) across two real 16K scenarios (`natural_diverse_doc` and `real_fact_retrieval_50pct`): (i) tighter deterministic worst-case bounds (frequency-split 8- and 16-band multi-balls, reduced block sizes $L_b=32$ and $L_b=16$, and full per-coordinate Quest-style min/max boxes), (ii) spherical-cap radius concentration $U_b(\gamma) = \langle q, c_b\rangle + \gamma \min(\|q\| r_{\mathrm{full}}, \|q_{\mathrm{lo}}\| r_{\mathrm{lo}} + \|q_{\mathrm{hi}}\| r_{\mathrm{hi}})$ paired with oracle $K=128$ similarity clustering, and (iii) Mode-B zero-extra-byte budgeted Top-K `MEB-Mean` ($\langle q_{\mathrm{rot}}, \mu_K^{(b)}\rangle$) versus Quest axis-aligned boxes ($2\times$ header bytes).

#### Honest Negative Findings: Deterministic $O(\sqrt{d})$ Slack and Spherical-Cap Concentration

Table 11 summarizes our deterministic bound ablation ($210.7\;\text{s}$ on Tesla T4, 100% certified under Theorem 1). Splitting keys into 8 or 16 RoPE frequency bands *widens* the Cauchy–Schwarz slack from $27.53$ to $30.32\text{–}32.03$ logit units on `natural_diverse_doc` ($28.46$ to $31.53\text{–}33.26$ on `real_fact_retrieval_50pct`) because summing independent per-band norms incurs a $\sqrt{B}$ triangle-inequality penalty. Shrinking block size to $L_b=16$ and switching to full per-coordinate min/max boxes (`coord_box_L16`, costing $+0.5078\;\text{b/elem}$, nearly $30\times$ more metadata than v1.0) still leaves a mean $U_b - \max s$ gap of $19.59\text{–}20.23$ logit units and yields only $0.0\%$ mean skip at $\varepsilon=10^{-4}$ and $0.0\%\text{–}0.1\%$ at $\varepsilon=10^{-2}$ (max head $1.0\%\text{–}4.3\%$). The geometric root cause is fundamental: in $d=128$ full-RoPE space, empirical within-block key radii stay nearly isotropic ($p_{50}=14.99$, $p_{90}=16.37$, $\max=17.34$), so any deterministic worst-case bound (ball, multi-band, or coordinate box) must guard against adversarial alignment of $q$ across all $d$ coordinates, adding $O(\sqrt{d})$ slack that exceeds the softmax dynamic range of natural text.

Relaxing the radius multiplier $\gamma \in [0.15, 1.00]$ on the exact $400\;\text{B}$ header confirms this geometric wall. On contiguous $L_b=128$ blocks, $\gamma=0.25$ maintains $100.0\%$ Top-1 agreement and $114.49\text{–}114.54\;\text{dB}$ SQNR versus dense, but skips only $3.5\%\text{–}4.0\%$ of blocks; pushing to $\gamma=0.15$ still reaches only $8.5\%\text{–}9.1\%$ skip while max-head $\ell_1$ spikes to $1.96\text{–}2.00$. Even replacing contiguous blocks with oracle $K=128$ similarity clustering lowers mean $r_{\mathrm{full}}$ only modestly ($17.35 \to 15.67$), yielding $4.3\%\text{–}5.4\%$ skip at $\gamma=0.25$ and $10.5\%\text{–}12.5\%$ at $\gamma=0.15$. Radius-thresholded ball pruning therefore cannot reach $80\%\text{–}95\%$ skip on full-RoPE natural text without switching to budgeted Top-K ranking.

**Table 11:** Honest negative findings for deterministic Theorem 1 bounds at $S=16{,}384$ on full-RoPE `Qwen/Qwen2.5-7B-Instruct` (5 spread layers `L00, L07, L14, L21, L27`). Every configuration satisfies Theorem 1 with $100.0\%$ Top-1 preservation, yet even $30\times$ heavier $L_b=16$ coordinate boxes retain an $O(\sqrt{d})$ logit gap of $19.59\text{–}20.23$ and fail to exceed $0.1\%$ mean skip.

| Deterministic Bound Config | Extra Meta (b/elem) | Mean $U_b - \max s$ (Nat / Fact) | Skip @ $\varepsilon=10^{-4}$ Mean (Max H) | Worst $\ell_1$ @ $10^{-4}$ | Skip @ $\varepsilon=10^{-2}$ (Nat / Fact) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v1.0_baseline_L128_2band` | +0.0171 | 27.53 / 28.46 | 0.0% (0.0% / 0.0%) | $0.00$ | 0.0% / 0.0% |
| `freqsplit_L128_8band` | +0.0200 | 30.32 / 31.53 | 0.0% (0.0% / 0.0%) | $0.00$ | 0.0% / 0.0% |
| `freqsplit_L128_16band` | +0.0239 | 32.03 / 33.26 | 0.0% (0.0% / 0.0%) | $0.00$ | 0.0% / 0.0% |
| `freqsplit_L32_8band` | +0.0801 | 26.28 / 27.30 | 0.0% (0.2% / 0.2%) | $3.90\times 10^{-11}$ | 0.0% / 0.0% |
| `freqsplit_L16_8band` | +0.1602 | 23.67 / 24.52 | 0.0% (1.2% / 3.2%) | $1.45\times 10^{-10}$ | 0.0% / 0.1% |
| `coord_box_L32` (Quest-style) | +0.2539 | 23.93 / 24.81 | 0.0% (0.0% / 0.0%) | $0.00$ | 0.0% / 0.0% |
| `coord_box_L16` (Quest-style) | +0.5078 | 19.59 / 20.23 | 0.0% (1.0% / 4.3%) | $4.00\times 10^{-9}$ | 0.0% / 0.1% |

#### Mode-B Zero-Extra-Byte Budgeted Top-K (`MEB-Mean`) vs. Quest Box and Live 28-Layer 16K Generation

Switching the same $400\;\text{B}$ v1.0 header to Mode-B budgeted Top-K ranking (`MEB-Mean`, $S_b = \langle q_{\mathrm{rot}}, \mu_K^{(b)}\rangle$, `0 B` extra) resolves full-RoPE 16K pruning at half the header traffic of Quest's two-vector min/max box. Table 12a reports 5-layer single-layer probes at $S=16{,}384$: across all three skip tiers ($80\% / 90\% / 95\%$, corresponding to $3.23\times / 5.93\times / 10.15\times$ CUDA speedup in Table 10), `MEB-Mean` beats Quest Box on attention SQNR vs. FP16 in both `natural_diverse_doc` ($7.25 / 6.32 / 4.97\;\text{dB}$ vs. $6.98 / 5.88 / 4.51\;\text{dB}$, $+0.27\text{ to }+0.46\;\text{dB}$) and `real_fact_retrieval_50pct` ($6.54 / 5.80 / 4.61\;\text{dB}$ vs. $6.52 / 5.53 / 4.30\;\text{dB}$), while improving 50%-depth fact-block retention at every budget ($74.4\%$ vs. $73.4\%$ at $80\%$, $68.8\%$ vs. $63.6\%$ at $90\%$, and $60.2\%$ vs. $50.9\%$ at $95\%$, a $+9.3$ percentage-point lead). Notably, `MEB-Mean` ($\mu_K$) outperforms `MEB-Centroid` ($c_{\mathrm{meb}}$, $43.2\%$ fact retention at $95\%$) by $+17.0$ percentage points because Bădoiu–Clarkson core-set iterations pull $c_{\mathrm{meb}}$ toward extremal outlier tokens rather than the expected key direction.

**Table 12a:** 16K single-layer budgeted Top-K ablation on `Qwen/Qwen2.5-7B-Instruct` (`L00, L07, L14, L21, L27`, $S=16{,}384$, $L_b=128$). `MEB-Mean` uses zero extra bytes beyond the existing $400\;\text{B}$ v1.0 header versus $2\times$ header size for Quest Min/Max Box.

| Selector (Header Cost) | Skip % | Natural SQNR vs. FP16 | Natural Top-1 vs. Q-Dense | 50% Fact SQNR vs. FP16 | 50% Fact Top-1 vs. Q-Dense | 50%-Depth Fact Blk Kept |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense 0% Reference | 0% | 8.46 dB | 100.0% | 7.46 dB | 100.0% | 100.0% |
| **`MEB-Mean` (0B extra, 400 B)** | 80% | **7.25 dB** | **98.7%** | **6.54 dB** | 99.3% | **74.4%** |
| `Quest Box` (2x header) | 80% | 6.98 dB | 98.2% | 6.52 dB | **99.5%** | 73.4% |
| `MEB-Centroid` $c_{\mathrm{meb}}$ (0B, abl.) | 80% | 7.18 dB | 98.4% | 6.51 dB | 99.1% | 69.3% |
| **`MEB-Mean` (0B extra, 400 B)** | 90% | **6.32 dB** | **97.3%** | **5.80 dB** | 98.4% | **68.8%** |
| `Quest Box` (2x header) | 90% | 5.88 dB | 96.4% | 5.53 dB | 97.3% | 63.6% |
| `MEB-Centroid` $c_{\mathrm{meb}}$ (0B, abl.) | 90% | 6.17 dB | 97.0% | 5.66 dB | **98.6%** | 57.1% |
| **`MEB-Mean` (0B extra, 400 B)** | 95% | **4.97 dB** | **95.3%** | **4.61 dB** | 96.6% | **60.2%** |
| `Quest Box` (2x header) | 95% | 4.51 dB | 93.8% | 4.30 dB | 93.9% | 50.9% |
| `MEB-Centroid` $c_{\mathrm{meb}}$ (0B, abl.) | 95% | 4.74 dB | 93.9% | 4.42 dB | **96.8%** | 43.2% |

To validate live multi-layer generation rather than single-layer attention alone, we quantized and GQA-aligned block-pruned **all 28/28 dense layers** live on `Qwen/Qwen2.5-7B-Instruct` at $S=16{,}384$ across three real 16K tasks (`fact_50pct`, `dual_needle_25_75`, and `natural_summary`, 20 greedy decode tokens each, $735.9\;\text{s}$ total on Tesla T4). Table 12b and Figure 5 summarize the complete live 28-layer results. At the primary $80\%$ skip operating point ($79.7\%$ actual skip, $26/128$ blocks active), `MEB-E8-3.0b + MEB-Mean` (`0 B` extra) achieves **$76.7\%$** mean Top-1 agreement versus exact FP16 and **$15.3/20$** mean exact prefix, matching exact FP16 for all $20/20$ tokens on both `fact_50pct` and `natural_summary`, beating `Quest Box 80%` ($58.3\%$ Top-1, $9.3/20$ prefix) by $+18.4$ percentage points and exceeding even $0\%$ dense quantized decoding ($56.7\%$, $9.0/20$) by suppressing distant distractor noise. At $95\%$ skip ($95.3\%$ actual, $6/128$ blocks), `MEB-Mean` sustains $48.3\%$ Top-1 and $9.7/20$ prefix (preserving $20/20$ on `fact_50pct`) versus $33.3\%$ and $6.7/20$ for `Quest Box` ($11/20$ on `fact_50pct`, a $+15.0$ percentage-point margin). At $90\%$ skip ($89.8\%$ actual), `MEB-Mean` maintains $20/20$ exact prefix on `fact_50pct` ($45.0\%$ aggregate Top-1), whereas `Quest Box` retains `natural_summary` longer ($73.3\%$ aggregate Top-1, $12.3/20$ prefix). Every evaluated configuration recalls $2/3$ planted 16K needles, matching the exact FP16 reference (which recalls `73914285` in `fact_50pct` and `Zephyr-47` in `dual_needle_25_75` within 20 greedy tokens). At $2.14\;\text{b/elem}$, `MEB-E8-2.0b-Sym + MEB-Mean 80%` likewise improves over its dense baseline ($55.0\%$ vs. $53.3\%$ Top-1, $11.0/20$ vs. $5.3/20$ exact prefix, $20/20$ on `natural_summary`).

**Table 12b:** Live 28-layer $S=16{,}384$ end-to-end greedy generation on `Qwen/Qwen2.5-7B-Instruct` (all 28/28 dense layers quantized and GQA-aligned block-pruned live across 3 real 16K tasks $\times$ 20 tokens on Tesla T4). Exact FP16 recalls $2/3$ needles across the 20-token window.

| Live 28-Layer 16K Configuration | Actual Skip % | Mean Top-1 vs. FP16 | Mean Prefix (/20) | Per-Task Prefix (Fact / Dual / Sum) | Mean Logit Cos | 16K Needles |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `MEB-E8-3.0b` (3.14b) Dense 0% | 0.0% | 56.7% | 9.0 | 10 / 6 / 11 | 0.98401 | 2/3 |
| **`MEB-E8-3.0b + MEB-Mean 80%` (0B extra)** | 79.7% | **76.7%** | **15.3** | **20 / 6 / 20** | 0.96491 | **2/3** |
| `MEB-E8-3.0b + Quest Box 80%` (2x hdr) | 79.7% | 58.3% | 9.3 | 11 / 6 / 11 | 0.96831 | 2/3 |
| `MEB-E8-3.0b + MEB-Mean 90%` (0B extra) | 89.8% | 45.0% | 9.0 | **20** / 4 / 3 | 0.95742 | 2/3 |
| `MEB-E8-3.0b + Quest Box 90%` (2x hdr) | 89.8% | **73.3%** | **12.3** | **20** / 6 / 11 | 0.96170 | 2/3 |
| **`MEB-E8-3.0b + MEB-Mean 95%` (0B extra)** | 95.3% | **48.3%** | **9.7** | **20 / 6 / 3** | 0.95108 | **2/3** |
| `MEB-E8-3.0b + Quest Box 95%` (2x hdr) | 95.3% | 33.3% | 6.7 | 11 / 6 / 3 | 0.94951 | 2/3 |
| `MEB-E8-2.0b-Sym` (2.14b) Dense 0% | 0.0% | 53.3% | 5.3 | 9 / 4 / 3 | 0.82856 | 2/3 |
| `MEB-E8-2.0b-Sym + MEB-Mean 80%` (0B extra) | 79.7% | **55.0%** | **11.0** | 9 / 4 / **20** | 0.81673 | 2/3 |
| `MEB-E8-2.0b-Sym + MEB-Mean 90%` (0B extra) | 89.8% | 26.7% | 5.3 | 9 / 4 / 3 | 0.83947 | 2/3 |

![Figure 5: MEB-E8-KV v1.1 16K Attention SQNR, 50%-Depth Fact Retention, and Live 28-Layer End-to-End Generation vs. Quest Box](../assets/meb_e8_v11_16k_e2e_vs_quest.png)
*Figure 5: Real-silicon $S=16{,}384$ validation of the v1.1 Mode-B zero-extra-byte `MEB-Mean` gate versus Quest Min/Max Box ($2\times$ header size) on `Qwen/Qwen2.5-7B-Instruct`. Left (Panel A): 5-layer attention SQNR versus FP16 (top) and 50%-depth fact-block retention (bottom), where `MEB-Mean` leads Quest at every skip tier ($+9.3$ percentage points at $95\%$ skip). Right (Panel B): live 28-layer end-to-end greedy generation Top-1 agreement (top) and exact prefix length (bottom), where `MEB-E8-3.0b + MEB-Mean` reaches $76.7\%$ Top-1 and $15.3/20$ prefix ($20/20$ on fact and summary) at $80\%$ skip and $48.3\%$ vs. $33.3\%$ at $95\%$ skip.*

### 5.7 Practical Applicability Across Dense, MoE, and MLA Models

Table 13 projects exact all-in KV footprints across four representative architectures using exact dimension-dependent metadata ($0.143\;\text{b/elem}$ at $d=256$, $0.152\;\text{b/elem}$ on DeepSeek-V3 MLA with $c_t^{KV} \in \mathbb{R}^{512}$ and $k_t^R \in \mathbb{R}^{64}$, and $0.207\;\text{b/elem}$ at $d=128$, versus TurboQuant's $0.250\;\text{b/elem}$ at $d=256$ and $0.500\;\text{b/elem}$ at $d=128$).

**Table 13:** Exact analytical KV-cache VRAM footprints (GiB) across hybrid MoE, pretrained MLA, and dense GQA architectures.

| Model Architecture | Context | BF16 | TQ-4bit | E8-3.0b | E8-2.0b-Sym | E8-1.5b |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen4-35B-A3B` (10 FA L, $H_{\mathrm{kv}}=2, d=256$) | 256K | 5.00 | 1.33 | 0.98 | 0.67 | 0.51 |
| *(30 layers $O(1)$ DeltaNet)* | 1M | 20.00 | 5.31 | 3.93 | 2.68 | 2.05 |
| DeepSeek-V3 MLA (61 L, $c_{\mathrm{kv}}=512, k_R=64$) | 256K | 17.16 | 4.56 | 3.38 | 2.31 | 1.77 |
| *(multiplicative on $56.9\times$ MLA)* | 1M | 68.62 | 18.23 | 13.52 | 9.23 | 7.09 |
| Dense 32B GQA-$8\times$ (64 L, $H_{\mathrm{kv}}=8, d=128$) | 128K | 32.00 | 9.00 | 6.41 | 4.41 | 3.41 |
| | 256K | 64.00 | 18.00 | 12.83 | 8.83 | 6.83 |
| Llama-3-70B GQA-$8\times$ (80 L, $H_{\mathrm{kv}}=8, d=128$) | 128K | 40.00 | 11.25 | 8.02 | 5.52 | 4.27 |
| | 256K | 80.00 | 22.50 | 16.04 | 11.04 | 8.54 |

On an $8\;\text{GB}$ consumer GPU (RTX 4060/5060 with a $7.50\;\text{GiB}$ usable WDDM ceiling), pairing a $6.811\;\text{GiB}$ 1.4-bit MoE weight stack with 256K KV fits within budget under `MEB-E8-KV-2.0b-Sym` ($6.811 + 0.670 = 7.481\;\text{GiB}$) and `MEB-E8-KV-1.5b` ($7.324\;\text{GiB}$), and `MEB-E8-KV-1.5b` ($0.513\;\text{GiB}$) also fits a $6.950\;\text{GiB}$ Q4-mixed weight stack ($7.463\;\text{GiB}$). TurboQuant-3bit ($7.827\;\text{GiB}$) and TurboQuant-4bit ($8.139\;\text{GiB}$) both overflow $7.50\;\text{GiB}$. At datacenter scale on $80\;\text{GB}$ H100 GPUs, `MEB-E8-KV-2.0b-Sym` shrinks DeepSeek-V3's 1M MLA cache from $68.62\;\text{GiB}$ to $9.23\;\text{GiB}$ ($423\times$ total compression relative to BF16 MHA), and reduces Llama-3-70B's 256K KV cache from $80.00\;\text{GiB}$ to $11.04\;\text{GiB}$.

## 6. Limitations and Conclusion

Four concrete limitations qualify our current results. First, at short context lengths ($L \le 32\text{K}$), per-element $E_8$ decode arithmetic and Stage-1 gate scan overhead favor dense 1D table lookup: at 1K (where Stage 1 auto-bypasses in $0.0\;\text{ms}$), `MEB-E8-KV-2.0b` takes $1.395\;\text{ms}$ ($1.567\;\text{ms}$ for `2.0b-Sym`) versus $0.500\;\text{ms}$ for Tensor-Core TQ4 Dense, and at 32K Stage-1 scanning ($1.984\;\text{ms}$) leaves `2.0b` ($3.402\;\text{ms}$) slightly behind TQ4 ($3.106\;\text{ms}$), though `1.5b` ($2.519\;\text{ms}$) crosses over at 32K and all tiers strongly dominate by 128K. Production runtimes should bypass Stage 1 ($\varepsilon = 0$) at short contexts ($L \le 4\text{K}$). Second, on high-entropy diffuse attention heads where mass spreads uniformly across context, MEB pruning cannot drop blocks under $\varepsilon = 10^{-4}$ and triggers automatic dense fallback (0% skip); while this preserves exact dense fidelity, $1.98\times\text{–}2.59\times$ VRAM savings, and a $2\times$ lower physical HBM floor, Tensor-Core TQ4 Dense ($117.484\;\text{ms}$ at 1M, $48.55\;\text{GB/s}$) is currently $1.28\times$ faster than `MEB-E8-KV-2.0b` Dense ($150.885\;\text{ms}$, $19.06\;\text{GB/s}$) and $1.59\times$ faster than `2.0b-Sym` Dense ($186.399\;\text{ms}$, $15.43\;\text{GB/s}$) on `sm_75` due to register-level $E_8$ Voronoi ALU cost. As soon as MEB skips at least 50% of blocks ($80\% = 3.23\times$, $90\% = 5.93\times$, $95\% = 10.15\times$, $98.4\% = 20.23\times$ at 1M), `MEB-E8-KV` strongly dominates in latency. Third, Proposition 1 implies a low-rate crossover below $R_K \approx 1.25\;\text{b/elem}$: as $\operatorname{NSR}(R_K)$ approaches 1, the radial variance factor $(1 - \operatorname{NSR})^{-1}$ grows rapidly and 1-bit QJL regains an advantage over zero-bit radial scaling. Fourth, although real-model activation fidelity and live 28-layer end-to-end greedy generation are verified on `Qwen4-35B-A3B` ($d=256$) and `Qwen/Qwen2.5-7B-Instruct` ($d=128$, up to $S=16{,}384$), the $98.3\%\text{–}99.96\%$ certified Mode-A skip rates at 256K and 1M were measured on topical and needle workloads using fixed-width Voronoi CUDA bitstreams. On full-RoPE dense natural text at $S=16{,}384$, Section 5.6 shows that deterministic worst-case bounds (even $L_b=16$ coordinate boxes) face an $O(\sqrt{d})$ logit gap ($19.6\text{–}33.3$) and fall back to exact dense execution under Mode A; full-RoPE dense long-context workloads should therefore select Mode-B budgeted Top-K `MEB-Mean` (`0 B` extra, $80\%$ skip default), which sacrifices Theorem 1's deterministic $\ell_1$ guarantee in exchange for predictable $3.23\times\text{–}10.15\times$ sparse execution and strong end-to-end quality ($76.7\%$ Top-1, $20/20$ on fact and summary at $80\%$ skip). Porting Mode-B `MEB-Mean` ranking directly into the `sm_75` Stage-1 CUDA kernel, quantifying the small fidelity delta between shell-packed and fixed-width Voronoi bitstreams, and accelerating dense 0%-skip $E_8$ Voronoi decoding toward the $240.72\;\text{GB/s}$ GDDR6 roofline remain immediate engineering priorities.

**MEB-E8-KV** shows that full-rank $E_8$ lattice quantization, zero-bit unbiased radial key scaling, and Dual-Mode MEB block gating (Mode-A certified Bădoiu–Clarkson pruning plus Mode-B zero-extra-byte budgeted Top-K `MEB-Mean` over the same $400\;\text{B}$ header) jointly overcome both the rate–distortion tax of scalar QJL quantizers and the $O(L)$ decode bandwidth wall of dense attention. Without offline calibration or low-rank truncation, it beats TurboQuant-4bit on 10/10 full-attention layers of `Qwen4-35B-A3B` ($+1.84\;\text{dB}$) and 27/28 dense layers of `Qwen/Qwen2.5-7B-Instruct` ($+4.11\;\text{dB}$) at $1.35\times$ less memory, sweeps 10/10 hybrid layers and 28/28 dense layers over TurboQuant-3bit at nearly half the memory of TurboQuant-4bit, outperforms Quest Min/Max boxes at half the header traffic on live 28-layer 16K generation ($76.7\%$ vs. $58.3\%$ at $80\%$ skip; $48.3\%$ vs. $33.3\%$ at $95\%$ skip), and executes 1M-token decode $20.23\times$ faster than Tensor-Core TurboQuant-4bit and $4.08\times$ below its physical GDDR6 bandwidth floor.

## References

1. M. Bădoiu and K. L. Clarkson. Smaller core-sets for balls. In *Proceedings of the Fourteenth Annual ACM-SIAM Symposium on Discrete Algorithms (SODA)*, pages 801–802, 2003.
2. J. H. Conway and N. J. A. Sloane. Fast quantizing and decoding algorithms for lattice quantizers and codes. *IEEE Transactions on Information Theory*, 28(2):227–232, 1982.
3. J. H. Conway and N. J. A. Sloane. *Sphere Packings, Lattices and Groups*. Springer-Verlag, New York, 1988.
4. DeepSeek-AI. DeepSeek-V2: A strong, economical, and efficient Mixture-of-Experts language model. *arXiv preprint arXiv:2405.04434*, 2024.
5. C. Hooper, S. Kim, H. Mohammadzadeh, M. W. Mahoney, Y. S. Shao, K. Keutzer, and A. Gholami. KVQuant: Towards 10 million context length LLM inference with KV cache quantization. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2024.
6. Z. Liu, J. Yuan, H. Jin, S. Zhong, Z. Xu, V. Braverman, B. Chen, and X. Hu. KIVI: A tuning-free asymmetric 2bit quantization for KV cache. In *Proceedings of the 41st International Conference on Machine Learning (ICML)*, 2024.
7. C. E. Shannon. Coding theorems for a discrete source with a fidelity criterion. *IRE National Convention Record*, Part 4:142–163, 1959.
8. J. Tang, Y. Zhao, K. Zhu, G. Xiao, B. Kasikci, and S. Han. Quest: Query-aware sparsity for efficient long-context LLM inference. In *Proceedings of the 41st International Conference on Machine Learning (ICML)*, 2024.
9. A. Tseng, J. Chee, Q. Sun, V. Kuleshov, and C. De Sa. QuIP#: Even better LLM quantization with Hadamard incoherence and lattice codebooks. In *Proceedings of the 41st International Conference on Machine Learning (ICML)*, 2024.
10. M. S. Viazovska. The sphere packing problem in dimension 8. *Annals of Mathematics*, 185(3):991–1015, 2017.
11. P. L. Zador. Asymptotic quantization error of continuous signals and the quantization dimension. *IEEE Transactions on Information Theory*, 28(2):139–149, 1982.
12. A. Zandieh, M. Daliri, M. Hadian, and V. Mirrokni. TurboQuant: Online vector quantization with near-optimal distortion rate. *arXiv preprint arXiv:2504.19874*, 2025. Reference implementation released under the Apache 2.0 license.
