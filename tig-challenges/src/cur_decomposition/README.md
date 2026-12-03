# CUR Decomposition

A [CUR decomposition](https://en.wikipedia.org/wiki/CUR_matrix_approximation) approximates a
matrix by a product

```
A ≈ C U R
```

where `C` is a subset of the columns of `A`, `R` is a subset of its rows, and `U` is a small
linking matrix. Because `C` and `R` are actual columns and rows of `A`, the approximation keeps the
interpretation and sparsity of the original data. CUR approximations are used for genetic data,
imaging and recommender systems.

For a target rank `k`, the algorithm returns exactly `k` distinct column indices and exactly `k`
distinct row indices. The verifier computes the linking matrix itself with a fixed routine, so a
solution contains indices only.

# Instance

One nonce has 8 related sub-instances `(A_s, k_s)`, built from shared random bases.

## Tracks

A track is `Track { n, m, poly }`: the matrix shape `m x n` and the spectrum shape (`poly = false`
for exponential decay, `true` for polynomial decay). The initial tracks are:

| m | n | spectrum |
|---:|---:|---|
| 2000 | 3000 | exponential |
| 4000 | 4000 | exponential |
| 2000 | 2000 | polynomial |
| 2000 | 3000 | polynomial |
| 8000 | 8000 | polynomial |

The other design constants are fixed (`constants.rs`):

- number of sub-instances: 8
- column-scaling parameter `delta = 10,000`
- spectral-decay parameter `a = 13`
- independent singular-value perturbation `epsilon ~ Uniform(-0.15, 0.15)`

## Generation

Let `tau = min(m, n)`. The nonce seed generates Gaussian matrices `G_U` (`m x tau`) and `G_V`
(`n x tau`). Their columns are scaled by a diagonal matrix `D` determined by `delta`, and one QR
factorisation of each gives orthonormal pools `U = (u_1, ..., u_tau)` and `V = (v_1, ..., v_tau)`.
These two QR factorisations are shared by all 8 sub-instances.

One true-rank ratio `alpha_s` is sampled from each stratum, and the true rank is
`r_s = round(alpha_s * tau)`:

```
[0.030, 0.055]  [0.055, 0.080]  [0.080, 0.105]  [0.105, 0.130]
[0.130, 0.155]  [0.155, 0.180]  [0.180, 0.200]  [0.200, 0.220]
```

One target-rank ratio `rho_s` is sampled from each stratum below. The 8 ratios are shuffled before
they are paired with the true ranks, and the target rank is `k_s = round(rho_s * r_s)`, clamped to
`[1, r_s - 1]`:

```
[0.10, 0.19]  [0.19, 0.28]  [0.28, 0.37]  [0.37, 0.46]
[0.46, 0.55]  [0.55, 0.64]  [0.64, 0.72]  [0.72, 0.80]
```

For each sub-instance independently:

1. sample `r_s` singular-vector indices `I_s` without replacement from the shared pools;
2. compute the base spectrum `f(r_s, j, a)` for `j = 0, ..., r_s - 1`:
   - exponential: `f = exp(-a * sqrt(j + 1) / sqrt(r_s + 1))`
   - polynomial: `f = c / ((j / r_s)^2 + c)` with `c = e^-a / (1 - e^-a)`
3. multiply every singular value by `1 + epsilon`, independently;
4. randomly re-pair the selected left and right singular vectors (permutation `pi`);
5. form `A_s = U[:, I_s] Sigma_s V[:, pi(I_s)]^T`.

Index sets may overlap between sub-instances, so the matrices share some singular directions but
differ in rank, spectrum, index set and left/right pairing.

Each sub-instance's `seed` field is a solver seed drawn from the generator's random stream after
the design is sampled. It is not the nonce seed, and the 8 solver seeds differ.

## Challenge and solution

```rust
pub struct Challenge {
    pub seed: [u8; 32],          // solver seed for this sub-instance
    pub m: i32,
    pub n: i32,
    pub target_k: i32,
    pub d_a_mat: CudaSlice<f32>, // column-major m x n matrix
    // hidden: the optimal rank-k Frobenius error
}

pub struct Solution {
    pub c_idxs: Vec<i32>, // length target_k, distinct, in [0, n)
    pub r_idxs: Vec<i32>, // length target_k, distinct, in [0, m)
}
```

`Challenge::fast_linking_matrix` and `Challenge::evaluate_fast_fnorm` are public. They are the
routine the verifier uses, so an algorithm can measure candidate index sets exactly as they will be
scored. The routine extracts `C` and `R` on the GPU, computes thin QR factorisations
`C = Qc Tc` and `R^T = Qr Tr`, and forms

```
U = Tc^-1 (Qc^T A Qr) Tr^-T
```

with cuSOLVER QR and cuBLAS GEMMs and triangular solves. It uses the smaller of the `k x n` and
`m x k` intermediate projections.

# Scoring

For sub-instance `s` with approximation `C U R` from the submitted indices:

```
q_s = ||A_s - C U R||_F / ||A_s - SVD_k(A_s)||_F
z_s = ln(max(q_s, 1)) / ln(k_s + 1)
score_s = 1 / (1 + z_s)
```

The denominator is known from generation: it is the square root of the sum of the squared
perturbed singular values after the largest `k_s`, so the verifier does not compute an SVD.
SVD-quality results score 1, and the literature threshold `q_s = k_s + 1` scores 1/2.

The sub-instance quality is `round(score_s * 1,000,000)`. A solution with no columns and no rows
scores 0. Any other solution with the wrong number of indices, an out-of-range index or a repeated
index is invalid.

The nonce quality is the mean of the 8 sub-instance qualities, rounded half up in integer
arithmetic: `(sum + 4) / 8`.

# Runtime

Each sub-instance is solved by its own call to the algorithm, with its own fuel cap. The nonce
fuel budget is split in proportion to per-sub-instance weights, currently `w_s = k_s` (a
placeholder pending calibration). A sub-instance that runs out of fuel keeps its last saved
solution, or the empty solution if it saved none.
