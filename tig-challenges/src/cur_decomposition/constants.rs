/// Number of sub-instances generated from one nonce seed.
pub const NUM_SUB_INSTANCES: usize = 8;

/// Spectral-decay exponent: σ_min ≈ exp(-L) for both spectrum shapes.
pub const L: f32 = 13.0;

/// Column-scaling parameter of the Gaussian matrices that are QR-factorised into the bases.
pub const DESIGN_DELTA: f32 = 10_000.0;

/// Spectral-decay parameter `a` of the design (equal to `L`).
pub const DESIGN_SPECTRUM_A: f32 = L;

/// Independent multiplicative perturbation applied to every singular value:
/// epsilon ~ Uniform(-0.15, 0.15).
pub const DESIGN_SPECTRUM_PERTURBATION: f32 = 0.15;

/// True-rank ratio strata, one per sub-instance: r_s = round(alpha_s * min(m, n)).
pub(super) const TRUE_RANK_STRATA: [(f64, f64); NUM_SUB_INSTANCES] = [
    (0.03, 0.055),
    (0.055, 0.08),
    (0.08, 0.105),
    (0.105, 0.13),
    (0.13, 0.155),
    (0.155, 0.18),
    (0.18, 0.20),
    (0.20, 0.22),
];

/// Target-rank ratio strata. The sampled ratios are shuffled before pairing with the true
/// ranks: k_s = round(rho_s * r_s).
pub(super) const TARGET_RATIO_STRATA: [(f64, f64); NUM_SUB_INSTANCES] = [
    (0.10, 0.19),
    (0.19, 0.28),
    (0.28, 0.37),
    (0.37, 0.46),
    (0.46, 0.55),
    (0.55, 0.64),
    (0.64, 0.72),
    (0.72, 0.80),
];

/// Block size of the element-wise generation kernels.
pub const MAX_THREADS_PER_BLOCK: u32 = 1024;

/// Launch shape of the Philox Gaussian kernel.
pub(super) const GAUSSIAN_THREADS_PER_BLOCK: u32 = 256;
pub(super) const GAUSSIAN_VALUES_PER_BATCH: usize = 4;
pub(super) const GAUSSIAN_MAX_BLOCKS: u32 = 1024;

/// Block size of the fast linking-matrix (fast-U) kernels.
pub(super) const FAST_U_THREADS_PER_BLOCK: u32 = 256;
