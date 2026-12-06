// Algorithm builds enable hide_verification, which makes the generation and scoring items
// private and unused there.
#![cfg_attr(feature = "hide_verification", allow(dead_code))]

use crate::QUALITY_PRECISION;
use anyhow::{anyhow, Result};
use core::ffi::c_int;
use cudarc::{
    cublas::{
        sys::{self as cublas_sys, cublasOperation_t},
        CudaBlas, Gemm, GemmConfig,
    },
    cusolver::{sys, DnHandle},
    driver::{
        CudaModule, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg,
    },
    runtime::sys::cudaDeviceProp,
};
use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};
use std::sync::Arc;

pub mod constants;
mod scoring;

use constants::{
    DESIGN_DELTA, DESIGN_SPECTRUM_A, DESIGN_SPECTRUM_PERTURBATION, FAST_U_THREADS_PER_BLOCK,
    GAUSSIAN_MAX_BLOCKS, GAUSSIAN_THREADS_PER_BLOCK, GAUSSIAN_VALUES_PER_BATCH,
    MAX_THREADS_PER_BLOCK, TARGET_RATIO_STRATA, TRUE_RANK_STRATA,
};
pub use constants::NUM_SUB_INSTANCES;
use scoring::score_from_errors;

// Fields are declared n, m, poly. Parsing accepts any key order; serialization sorts the keys,
// so a track serializes as "m=..,n=..,poly=..".
impl_kv_string_serde! {
    Track {
        n: i32,
        m: i32,
        poly: bool,
    }
}

impl_base64_serde! {
    Solution {
        c_idxs: Vec<i32>,
        r_idxs: Vec<i32>,
    }
}

impl Solution {
    pub fn new() -> Self {
        Self {
            c_idxs: Vec::new(),
            r_idxs: Vec::new(),
        }
    }
}

/// One sub-instance of the CUR decomposition challenge. A nonce has `NUM_SUB_INSTANCES` of
/// them, built by `Challenge::generate_sub_instances`.
pub struct Challenge {
    /// Solver seed for this sub-instance, drawn from the generator RNG. It is not the nonce
    /// seed, and it differs between sub-instances.
    pub seed: [u8; 32],
    pub m: i32,
    pub n: i32,
    pub target_k: i32,
    /// Column-major m x n matrix.
    pub d_a_mat: CudaSlice<f32>,
    optimal_fnorm: f32,
}

/// Parameters of the shared-basis generator.
#[derive(Clone, Copy, Debug)]
struct DesignGenerationConfig {
    m: i32,
    n: i32,
    delta: f32,
    poly: bool,
    spectrum_a: f32,
}

fn design_config(track: &Track) -> DesignGenerationConfig {
    DesignGenerationConfig {
        m: track.m,
        n: track.n,
        delta: DESIGN_DELTA,
        poly: track.poly,
        spectrum_a: DESIGN_SPECTRUM_A,
    }
}

/// Sampled parameters and hidden spectral data for one sub-instance.
// The stratum and ratio fields are read only by tests.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Debug, PartialEq)]
struct DesignSubInstanceMetadata {
    sub_idx: usize,
    true_rank_stratum: usize,
    target_ratio_stratum: usize,
    true_rank_ratio: f64,
    true_rank: i32,
    target_rank_ratio: f64,
    target_k: i32,
    singular_indices: Vec<i32>,
    right_pairing: Vec<i32>,
    singular_values: Vec<f32>,
    solver_seed: [u8; 32],
}

/// Launch enough Philox threads to cover small matrices directly, while
/// bounding state initialization for large matrices. Each thread advances an
/// independent counter-based stream and fills the rest with a grid-stride loop.
fn gaussian_launch_config(elements: usize) -> LaunchConfig {
    let batches = elements.div_ceil(GAUSSIAN_VALUES_PER_BATCH);
    let required_blocks = batches.div_ceil(GAUSSIAN_THREADS_PER_BLOCK as usize);
    let blocks = required_blocks
        .clamp(1, GAUSSIAN_MAX_BLOCKS as usize)
        .try_into()
        .expect("Gaussian grid cap fits in u32");
    LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (GAUSSIAN_THREADS_PER_BLOCK, 1, 1),
        shared_mem_bytes: 0,
    }
}

fn element_launch_config(elements: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (
            (elements as u32 + MAX_THREADS_PER_BLOCK - 1) / MAX_THREADS_PER_BLOCK,
            1,
            1,
        ),
        block_dim: (MAX_THREADS_PER_BLOCK, 1, 1),
        shared_mem_bytes: 0,
    }
}

fn design_singular_values<R: Rng + ?Sized>(
    true_rank: i32,
    poly: bool,
    spectrum_a: f32,
    rng: &mut R,
) -> Vec<f32> {
    let rank = true_rank as f32;
    let c = (-spectrum_a).exp() / (1.0 - (-spectrum_a).exp());
    (0..true_rank)
        .map(|j| {
            let base = if poly {
                let x = j as f32 / rank;
                c / (x * x + c)
            } else {
                (-spectrum_a * ((j + 1) as f32).sqrt() / (rank + 1.0).sqrt()).exp()
            };
            base * (1.0
                + rng.gen_range(-DESIGN_SPECTRUM_PERTURBATION..=DESIGN_SPECTRUM_PERTURBATION))
        })
        .collect()
}

/// Sample the eight ranks, ratios, overlapping index sets, spectra, random left/right
/// pairings and solver seeds without allocating any GPU memory. Every caller samples all
/// eight sub-instances, so the RNG stream does not depend on which sub-instances are built.
fn sample_design_metadata(
    seed: &[u8; 32],
    config: &DesignGenerationConfig,
) -> Result<Vec<DesignSubInstanceMetadata>> {
    let tau = config.m.min(config.n);
    if config.m < 2 || config.n < 2 {
        return Err(anyhow!("m and n must both be at least 2"));
    }
    if !config.delta.is_finite() || config.delta < 1.0 {
        return Err(anyhow!("delta must be finite and at least 1"));
    }
    if !config.spectrum_a.is_finite() || config.spectrum_a <= 0.0 {
        return Err(anyhow!("spectrum_a must be finite and positive"));
    }
    let mut rng = StdRng::from_seed(*seed);
    let mut true_rank_samples = Vec::with_capacity(NUM_SUB_INSTANCES);
    let mut target_ratio_samples = Vec::with_capacity(NUM_SUB_INSTANCES);
    for sub_idx in 0..NUM_SUB_INSTANCES {
        let (alpha_min, alpha_max) = TRUE_RANK_STRATA[sub_idx];
        let alpha = rng.gen_range(alpha_min..=alpha_max);
        let true_rank = ((alpha * tau as f64).round() as i32).clamp(2, tau);
        true_rank_samples.push((sub_idx, alpha, true_rank));

        let (rho_min, rho_max) = TARGET_RATIO_STRATA[sub_idx];
        target_ratio_samples.push((sub_idx, rng.gen_range(rho_min..=rho_max)));
    }
    target_ratio_samples.shuffle(&mut rng);

    let mut metadata = Vec::with_capacity(NUM_SUB_INSTANCES);
    for (sub_idx, true_rank_ratio, true_rank) in true_rank_samples {
        let (target_ratio_stratum, target_rank_ratio) = target_ratio_samples[sub_idx];
        let target_k =
            ((target_rank_ratio * true_rank as f64).round() as i32).clamp(1, true_rank - 1);

        let mut singular_indices: Vec<i32> = (0..tau).collect();
        singular_indices.shuffle(&mut rng);
        singular_indices.truncate(true_rank as usize);

        let singular_values =
            design_singular_values(true_rank, config.poly, config.spectrum_a, &mut rng);
        let mut right_pairing: Vec<i32> = (0..true_rank).collect();
        right_pairing.shuffle(&mut rng);

        metadata.push(DesignSubInstanceMetadata {
            sub_idx,
            true_rank_stratum: sub_idx,
            target_ratio_stratum,
            true_rank_ratio,
            true_rank,
            target_rank_ratio,
            target_k,
            singular_indices,
            right_pairing,
            singular_values,
            solver_seed: [0; 32],
        });
    }
    // Solver seeds are drawn last, in index order, so the planted design is unchanged from
    // the generator without them.
    for md in metadata.iter_mut() {
        md.solver_seed = rng.gen::<[u8; 32]>();
    }
    Ok(metadata)
}

/// True if any value occurs more than once.
fn has_duplicates(idxs: &[i32]) -> bool {
    let mut sorted = idxs.to_vec();
    sorted.sort_unstable();
    sorted.windows(2).any(|w| w[0] == w[1])
}

/// Err on an empty list, an index >= NUM_SUB_INSTANCES, or a duplicate.
fn validate_sub_instance_indices(indices: &[usize]) -> Result<()> {
    if indices.is_empty() {
        return Err(anyhow!("at least one sub-instance index is required"));
    }
    let mut seen = [false; NUM_SUB_INSTANCES];
    for &index in indices {
        if index >= NUM_SUB_INSTANCES {
            return Err(anyhow!(
                "sub-instance index {} is out of range [0, {})",
                index,
                NUM_SUB_INSTANCES
            ));
        }
        if seen[index] {
            return Err(anyhow!("sub-instance index {} is repeated", index));
        }
        seen[index] = true;
    }
    Ok(())
}

conditional_pub!(
    fn aggregate_quality(sub_qualities: &[i32]) -> Result<i32> {
        if sub_qualities.len() != NUM_SUB_INSTANCES {
            return Err(anyhow!(
                "Expected {} CUR sub-instance qualities, got {}",
                NUM_SUB_INSTANCES,
                sub_qualities.len()
            ));
        }
        for (index, &quality) in sub_qualities.iter().enumerate() {
            if !(0..=QUALITY_PRECISION).contains(&quality) {
                return Err(anyhow!(
                    "CUR sub-instance quality at index {} must be in [0, {}], got {}",
                    index,
                    QUALITY_PRECISION,
                    quality
                ));
            }
        }
        // Integer mean, rounded half up.
        let count = NUM_SUB_INSTANCES as i64;
        let sum: i64 = sub_qualities.iter().map(|&quality| quality as i64).sum();
        Ok(((sum + count / 2) / count) as i32)
    }
);

fn fast_u_launch_config(elements: usize) -> Result<LaunchConfig> {
    let blocks = elements
        .div_ceil(FAST_U_THREADS_PER_BLOCK as usize)
        .try_into()
        .map_err(|_| anyhow!("fast-U kernel launch is too large"))?;
    Ok(LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (FAST_U_THREADS_PER_BLOCK, 1, 1),
        shared_mem_bytes: 0,
    })
}

/// Compute a thin QR factorisation in place and retain the k x k upper
/// triangular factor before GEQRF's packed reflectors are expanded into Q.
fn thin_qr_with_r(
    cusolver: &DnHandle,
    module: &Arc<CudaModule>,
    stream: &Arc<CudaStream>,
    d_q: &mut CudaSlice<f32>,
    rows: i32,
    rank: i32,
) -> Result<CudaSlice<f32>> {
    if rows < rank || rank < 1 {
        return Err(anyhow!(
            "thin QR requires rows >= rank >= 1, got {}x{}",
            rows,
            rank
        ));
    }

    let mut geqrf_lwork = 0;
    unsafe {
        sys::cusolverDnSgeqrf_bufferSize(
            cusolver.cu(),
            rows,
            rank,
            d_q.device_ptr_mut(stream).0 as *mut f32,
            rows,
            &mut geqrf_lwork,
        )
        .result()?;
    }
    let mut d_geqrf_work = stream.alloc_zeros::<f32>((geqrf_lwork as usize).max(1))?;
    let mut d_info = stream.alloc_zeros::<c_int>(1)?;
    let mut d_tau = stream.alloc_zeros::<f32>(rank as usize)?;
    unsafe {
        sys::cusolverDnSgeqrf(
            cusolver.cu(),
            rows,
            rank,
            d_q.device_ptr_mut(stream).0 as *mut f32,
            rows,
            d_tau.device_ptr_mut(stream).0 as *mut f32,
            d_geqrf_work.device_ptr_mut(stream).0 as *mut f32,
            geqrf_lwork,
            d_info.device_ptr_mut(stream).0 as *mut c_int,
        )
        .result()?;
    }
    stream.synchronize()?;
    let info = stream.memcpy_dtov(&d_info)?[0];
    if info != 0 {
        return Err(anyhow!("fast-U GEQRF failed with info={}", info));
    }
    drop(d_geqrf_work);

    let mut d_r = stream.alloc_zeros::<f32>((rank * rank) as usize)?;
    let extract_upper = module.load_function("extract_upper_triangular_kernel")?;
    unsafe {
        stream
            .launch_builder(&extract_upper)
            .arg(&*d_q)
            .arg(&mut d_r)
            .arg(&rows)
            .arg(&rank)
            .launch(fast_u_launch_config((rank * rank) as usize)?)?;
    }

    let mut orgqr_lwork = 0;
    unsafe {
        sys::cusolverDnSorgqr_bufferSize(
            cusolver.cu(),
            rows,
            rank,
            rank,
            d_q.device_ptr_mut(stream).0 as *const f32,
            rows,
            d_tau.device_ptr_mut(stream).0 as *const f32,
            &mut orgqr_lwork,
        )
        .result()?;
    }
    let mut d_orgqr_work = stream.alloc_zeros::<f32>((orgqr_lwork as usize).max(1))?;
    unsafe {
        sys::cusolverDnSorgqr(
            cusolver.cu(),
            rows,
            rank,
            rank,
            d_q.device_ptr_mut(stream).0 as *mut f32,
            rows,
            d_tau.device_ptr_mut(stream).0 as *const f32,
            d_orgqr_work.device_ptr_mut(stream).0 as *mut f32,
            orgqr_lwork,
            d_info.device_ptr_mut(stream).0 as *mut c_int,
        )
        .result()?;
    }
    stream.synchronize()?;
    let info = stream.memcpy_dtov(&d_info)?[0];
    if info != 0 {
        return Err(anyhow!("fast-U ORGQR failed with info={}", info));
    }
    Ok(d_r)
}

impl Challenge {
    /// Generate one shared orthonormal basis: a column-scaled Gaussian matrix, then QR
    /// (GEQRF plus explicit-Q ORGQR).
    fn generate_design_basis(
        module: &Arc<CudaModule>,
        stream: &Arc<CudaStream>,
        rows: i32,
        tau: i32,
        delta: f32,
        seed: u64,
    ) -> Result<CudaSlice<f32>> {
        let cusolver = DnHandle::new(stream.clone())?;
        let gaussian_matrix_kernel = module.load_function("gaussian_matrix_kernel_philox")?;
        let mut d_basis = stream.alloc_zeros::<f32>((rows * tau) as usize)?;

        unsafe {
            stream
                .launch_builder(&gaussian_matrix_kernel)
                .arg(&mut d_basis)
                .arg(&rows)
                .arg(&tau)
                .arg(&delta)
                .arg(&seed)
                .launch(gaussian_launch_config(rows as usize * tau as usize))?;
        }

        let mut lwork = 0;
        unsafe {
            sys::cusolverDnSgeqrf_bufferSize(
                cusolver.cu(),
                rows,
                tau,
                d_basis.device_ptr_mut(stream).0 as *mut f32,
                rows,
                &mut lwork,
            )
            .result()?;
        }
        let mut d_work = stream.alloc_zeros::<f32>((lwork as usize).max(1))?;
        let mut d_info = stream.alloc_zeros::<c_int>(1)?;
        let mut d_tau = stream.alloc_zeros::<f32>(tau as usize)?;
        unsafe {
            sys::cusolverDnSgeqrf(
                cusolver.cu(),
                rows,
                tau,
                d_basis.device_ptr_mut(stream).0 as *mut f32,
                rows,
                d_tau.device_ptr_mut(stream).0 as *mut f32,
                d_work.device_ptr_mut(stream).0 as *mut f32,
                lwork,
                d_info.device_ptr_mut(stream).0 as *mut c_int,
            )
            .result()?;
        }

        let mut lwork_q = 0;
        unsafe {
            sys::cusolverDnSorgqr_bufferSize(
                cusolver.cu(),
                rows,
                tau,
                tau,
                d_basis.device_ptr_mut(stream).0 as *const f32,
                rows,
                d_tau.device_ptr_mut(stream).0 as *const f32,
                &mut lwork_q,
            )
            .result()?;
        }
        let mut d_work_q = stream.alloc_zeros::<f32>((lwork_q as usize).max(1))?;
        unsafe {
            sys::cusolverDnSorgqr(
                cusolver.cu(),
                rows,
                tau,
                tau,
                d_basis.device_ptr_mut(stream).0 as *mut f32,
                rows,
                d_tau.device_ptr_mut(stream).0 as *const f32,
                d_work_q.device_ptr_mut(stream).0 as *mut f32,
                lwork_q,
                d_info.device_ptr_mut(stream).0 as *mut c_int,
            )
            .result()?;
        }
        stream.synchronize()?;
        let info = stream.memcpy_dtov(&d_info)?;
        if info[0] != 0 {
            return Err(anyhow!("QR factorization failed with info={}", info[0]));
        }
        Ok(d_basis)
    }

    // Fuel weights of the sub-instances, in index order: w_i = target_k_i. CPU-only.
    conditional_pub!(
        fn sub_instance_fuel_weights(seed: &[u8; 32], track: &Track) -> Result<Vec<u64>> {
            let metadata = sample_design_metadata(seed, &design_config(track))?;
            metadata
                .iter()
                .map(|md| {
                    if md.target_k < 1 {
                        Err(anyhow!("target_k must be at least 1, got {}", md.target_k))
                    } else {
                        Ok(md.target_k as u64)
                    }
                })
                .collect()
        }
    );

    // Generate the requested sub-instances, in the order of `indices`. Metadata for all eight
    // is sampled and both shared bases are built on every call; extraction, scaling and the
    // GEMM run only for the requested indices. Sub-instance i is therefore bit-identical
    // whichever subset it is generated in.
    conditional_pub!(
        fn generate_sub_instances(
            seed: &[u8; 32],
            track: &Track,
            indices: &[usize],
            module: Arc<CudaModule>,
            stream: Arc<CudaStream>,
            _prop: &cudaDeviceProp,
        ) -> Result<Vec<Self>> {
            validate_sub_instance_indices(indices)?;
            let config = design_config(track);
            let metadata = sample_design_metadata(seed, &config)?;
            let m = config.m;
            let n = config.n;
            let tau = m.min(n);
            let u_seed = u64::from_le_bytes(seed[0..8].try_into()?)
                ^ u64::from_le_bytes(seed[8..16].try_into()?);
            let v_seed = u64::from_le_bytes(seed[16..24].try_into()?)
                ^ u64::from_le_bytes(seed[24..32].try_into()?);
            let d_u_pool =
                Self::generate_design_basis(&module, &stream, m, tau, config.delta, u_seed)?;
            let d_v_pool =
                Self::generate_design_basis(&module, &stream, n, tau, config.delta, v_seed)?;

            let cublas = CudaBlas::new(stream.clone())?;
            let extract_columns = module.load_function("extract_columns_kernel")?;
            let scale_columns = module.load_function("scale_columns_kernel")?;
            let mut challenges = Vec::with_capacity(indices.len());

            for &index in indices {
                let md = &metadata[index];
                let rank = md.true_rank;
                let rank_size = rank as usize;
                let d_left_indices = stream.memcpy_stod(&md.singular_indices)?;
                let right_indices: Vec<i32> = md
                    .right_pairing
                    .iter()
                    .map(|&position| md.singular_indices[position as usize])
                    .collect();
                let d_right_indices = stream.memcpy_stod(&right_indices)?;
                let mut d_left = stream.alloc_zeros::<f32>(m as usize * rank_size)?;
                let mut d_right = stream.alloc_zeros::<f32>(n as usize * rank_size)?;

                unsafe {
                    stream
                        .launch_builder(&extract_columns)
                        .arg(&d_u_pool)
                        .arg(&mut d_left)
                        .arg(&m)
                        .arg(&tau)
                        .arg(&rank)
                        .arg(&d_left_indices)
                        .launch(element_launch_config(m as usize * rank_size))?;
                    stream
                        .launch_builder(&extract_columns)
                        .arg(&d_v_pool)
                        .arg(&mut d_right)
                        .arg(&n)
                        .arg(&tau)
                        .arg(&rank)
                        .arg(&d_right_indices)
                        .launch(element_launch_config(n as usize * rank_size))?;
                }
                let d_singular_values = stream.memcpy_stod(&md.singular_values)?;
                unsafe {
                    stream
                        .launch_builder(&scale_columns)
                        .arg(&mut d_left)
                        .arg(&m)
                        .arg(&rank)
                        .arg(&d_singular_values)
                        .launch(element_launch_config(m as usize * rank_size))?;
                }

                let mut d_a_mat = stream.alloc_zeros::<f32>((m * n) as usize)?;
                unsafe {
                    cublas.gemm(
                        GemmConfig {
                            transa: cublasOperation_t::CUBLAS_OP_N,
                            transb: cublasOperation_t::CUBLAS_OP_T,
                            m,
                            n,
                            k: rank,
                            alpha: 1.0,
                            lda: m,
                            ldb: n,
                            beta: 0.0,
                            ldc: m,
                        },
                        &d_left,
                        &d_right,
                        &mut d_a_mat,
                    )?;
                }
                stream.synchronize()?;

                let mut sorted_singular_values = md.singular_values.clone();
                sorted_singular_values.sort_by(|a, b| b.abs().total_cmp(&a.abs()));
                let optimal_fnorm = sorted_singular_values[md.target_k as usize..]
                    .iter()
                    .map(|value| value * value)
                    .sum::<f32>()
                    .sqrt();
                challenges.push(Challenge {
                    seed: md.solver_seed,
                    m,
                    n,
                    target_k: md.target_k,
                    d_a_mat,
                    optimal_fnorm,
                });
            }
            Ok(challenges)
        }
    );

    // The optimal rank-k Frobenius error of this sub-instance (the score denominator).
    conditional_pub!(
        fn optimal_fnorm(&self) -> f32 {
            self.optimal_fnorm
        }
    );

    fn validate_index_sets(&self, c_idxs: &[i32], r_idxs: &[i32]) -> Result<()> {
        let target_k = self.target_k as usize;
        if c_idxs.len() != target_k {
            return Err(anyhow!(
                "Solution must select exactly {} columns, but got {}",
                target_k,
                c_idxs.len()
            ));
        }
        if r_idxs.len() != target_k {
            return Err(anyhow!(
                "Solution must select exactly {} rows, but got {}",
                target_k,
                r_idxs.len()
            ));
        }
        for (position, &idx) in c_idxs.iter().enumerate() {
            if !(0..self.n).contains(&idx) {
                return Err(anyhow!(
                    "c_idxs[{}] = {} is out of bounds [0, {})",
                    position,
                    idx,
                    self.n
                ));
            }
        }
        for (position, &idx) in r_idxs.iter().enumerate() {
            if !(0..self.m).contains(&idx) {
                return Err(anyhow!(
                    "r_idxs[{}] = {} is out of bounds [0, {})",
                    position,
                    idx,
                    self.m
                ));
            }
        }
        // Sorted copies, not a HashSet: std's RandomState makes the probe count (and so the
        // instrumented fuel and runtime signature) differ between runs.
        if has_duplicates(c_idxs) {
            return Err(anyhow!("Solution column indices must be distinct"));
        }
        if has_duplicates(r_idxs) {
            return Err(anyhow!("Solution row indices must be distinct"));
        }
        Ok(())
    }

    /// Canonical deterministic fast-U implementation used by the verifier.
    /// Innovators may call it to assess candidate index sets locally. It
    /// computes C=Qc*Tc and R^T=Qr*Tr with thin GPU QR, forms
    /// Qc^T*A*Qr with cuBLAS GEMMs, and applies the two triangular solves
    /// U=Tc^{-1}(Qc^T*A*Qr)Tr^{-T}. The smaller of the two possible projection
    /// buffers (k*n or m*k) is selected to reduce peak GPU memory.
    fn fast_linking_matrix_device(
        &self,
        c_idxs: &[i32],
        r_idxs: &[i32],
        module: &Arc<CudaModule>,
        stream: &Arc<CudaStream>,
    ) -> Result<CudaSlice<f32>> {
        use cublas_sys::{cublasDiagType_t, cublasFillMode_t, cublasSideMode_t};

        self.validate_index_sets(c_idxs, r_idxs)?;
        let m = self.m;
        let n = self.n;
        let k = self.target_k;
        let m_size = m as usize;
        let n_size = n as usize;
        let k_size = k as usize;

        let d_c_idxs = stream.memcpy_stod(c_idxs)?;
        let d_r_idxs = stream.memcpy_stod(r_idxs)?;
        let mut d_qc = stream.alloc_zeros::<f32>(m_size * k_size)?;
        let mut d_qr = stream.alloc_zeros::<f32>(n_size * k_size)?;
        let extract_columns = module.load_function("extract_columns_kernel")?;
        let extract_rows_transposed = module.load_function("extract_rows_transposed_kernel")?;
        unsafe {
            stream
                .launch_builder(&extract_columns)
                .arg(&self.d_a_mat)
                .arg(&mut d_qc)
                .arg(&m)
                .arg(&n)
                .arg(&k)
                .arg(&d_c_idxs)
                .launch(fast_u_launch_config(m_size * k_size)?)?;
            stream
                .launch_builder(&extract_rows_transposed)
                .arg(&self.d_a_mat)
                .arg(&mut d_qr)
                .arg(&m)
                .arg(&n)
                .arg(&k)
                .arg(&d_r_idxs)
                .launch(fast_u_launch_config(n_size * k_size)?)?;
        }

        let cublas = CudaBlas::new(stream.clone())?;
        let cusolver = DnHandle::new(stream.clone())?;
        let d_tc = thin_qr_with_r(&cusolver, module, stream, &mut d_qc, m, k)?;
        let d_tr = thin_qr_with_r(&cusolver, module, stream, &mut d_qr, n, k)?;
        let mut d_u = stream.alloc_zeros::<f32>(k_size * k_size)?;

        if n <= m {
            // projected = Qc^T*A (k x n), then U numerator = projected*Qr.
            let mut d_projected = stream.alloc_zeros::<f32>(k_size * n_size)?;
            unsafe {
                cublas.gemm(
                    GemmConfig {
                        transa: cublasOperation_t::CUBLAS_OP_T,
                        transb: cublasOperation_t::CUBLAS_OP_N,
                        m: k,
                        n,
                        k: m,
                        alpha: 1.0,
                        lda: m,
                        ldb: m,
                        beta: 0.0,
                        ldc: k,
                    },
                    &d_qc,
                    &self.d_a_mat,
                    &mut d_projected,
                )?;
                cublas.gemm(
                    GemmConfig {
                        transa: cublasOperation_t::CUBLAS_OP_N,
                        transb: cublasOperation_t::CUBLAS_OP_N,
                        m: k,
                        n: k,
                        k: n,
                        alpha: 1.0,
                        lda: k,
                        ldb: n,
                        beta: 0.0,
                        ldc: k,
                    },
                    &d_projected,
                    &d_qr,
                    &mut d_u,
                )?;
            }
        } else {
            // projected = A*Qr (m x k), then U numerator = Qc^T*projected.
            let mut d_projected = stream.alloc_zeros::<f32>(m_size * k_size)?;
            unsafe {
                cublas.gemm(
                    GemmConfig {
                        transa: cublasOperation_t::CUBLAS_OP_N,
                        transb: cublasOperation_t::CUBLAS_OP_N,
                        m,
                        n: k,
                        k: n,
                        alpha: 1.0,
                        lda: m,
                        ldb: n,
                        beta: 0.0,
                        ldc: m,
                    },
                    &self.d_a_mat,
                    &d_qr,
                    &mut d_projected,
                )?;
                cublas.gemm(
                    GemmConfig {
                        transa: cublasOperation_t::CUBLAS_OP_T,
                        transb: cublasOperation_t::CUBLAS_OP_N,
                        m: k,
                        n: k,
                        k: m,
                        alpha: 1.0,
                        lda: m,
                        ldb: m,
                        beta: 0.0,
                        ldc: k,
                    },
                    &d_qc,
                    &d_projected,
                    &mut d_u,
                )?;
            }
        }

        let one = 1.0f32;
        unsafe {
            cublas_sys::cublasStrsm_v2(
                *cublas.handle(),
                cublasSideMode_t::CUBLAS_SIDE_LEFT,
                cublasFillMode_t::CUBLAS_FILL_MODE_UPPER,
                cublasOperation_t::CUBLAS_OP_N,
                cublasDiagType_t::CUBLAS_DIAG_NON_UNIT,
                k,
                k,
                &one,
                d_tc.device_ptr(stream).0 as *const f32,
                k,
                d_u.device_ptr_mut(stream).0 as *mut f32,
                k,
            )
            .result()?;
            cublas_sys::cublasStrsm_v2(
                *cublas.handle(),
                cublasSideMode_t::CUBLAS_SIDE_RIGHT,
                cublasFillMode_t::CUBLAS_FILL_MODE_UPPER,
                cublasOperation_t::CUBLAS_OP_T,
                cublasDiagType_t::CUBLAS_DIAG_NON_UNIT,
                k,
                k,
                &one,
                d_tr.device_ptr(stream).0 as *const f32,
                k,
                d_u.device_ptr_mut(stream).0 as *mut f32,
                k,
            )
            .result()?;
        }

        // Validate the GPU result without copying the full k x k matrix back.
        let mut u_norm = 0.0f32;
        unsafe {
            cublas_sys::cublasSnrm2_v2(
                *cublas.handle(),
                (k * k) as c_int,
                d_u.device_ptr(stream).0 as *const f32,
                1,
                &mut u_norm,
            )
            .result()?;
        }
        stream.synchronize()?;
        if !u_norm.is_finite() {
            return Err(anyhow!(
                "fast-U QR solve produced a non-finite linking matrix"
            ));
        }
        Ok(d_u)
    }

    /// Calculate the canonical verifier linking matrix on the GPU and return it
    /// in column-major order. Innovators can call this exact routine for local
    /// diagnostics, but U is never part of a submitted solution.
    pub fn fast_linking_matrix(
        &self,
        c_idxs: &[i32],
        r_idxs: &[i32],
        module: Arc<CudaModule>,
        stream: Arc<CudaStream>,
    ) -> Result<Vec<f32>> {
        let d_u = self.fast_linking_matrix_device(c_idxs, r_idxs, &module, &stream)?;
        Ok(stream.memcpy_dtov(&d_u)?)
    }

    fn evaluate_fnorm_with_device_u(
        &self,
        c_idxs: &[i32],
        r_idxs: &[i32],
        d_u: &CudaSlice<f32>,
        module: &Arc<CudaModule>,
        stream: &Arc<CudaStream>,
    ) -> Result<f32> {
        let m = self.m;
        let n = self.n;
        let k = self.target_k;
        let c_size = m as usize * k as usize;
        let r_size = k as usize * n as usize;
        let mut d_c = stream.alloc_zeros::<f32>(c_size)?;
        let mut d_r = stream.alloc_zeros::<f32>(r_size)?;
        let mut d_cu = stream.alloc_zeros::<f32>(c_size)?;
        let mut d_cur = stream.alloc_zeros::<f32>(m as usize * n as usize)?;
        let d_c_idxs = stream.memcpy_stod(c_idxs)?;
        let d_r_idxs = stream.memcpy_stod(r_idxs)?;
        let extract_columns = module.load_function("extract_columns_kernel")?;
        let extract_rows = module.load_function("extract_rows_kernel")?;
        unsafe {
            stream
                .launch_builder(&extract_columns)
                .arg(&self.d_a_mat)
                .arg(&mut d_c)
                .arg(&m)
                .arg(&n)
                .arg(&k)
                .arg(&d_c_idxs)
                .launch(fast_u_launch_config(c_size)?)?;
            stream
                .launch_builder(&extract_rows)
                .arg(&self.d_a_mat)
                .arg(&mut d_r)
                .arg(&m)
                .arg(&n)
                .arg(&k)
                .arg(&d_r_idxs)
                .launch(fast_u_launch_config(r_size)?)?;
        }

        let cublas = CudaBlas::new(stream.clone())?;
        unsafe {
            cublas.gemm(
                GemmConfig {
                    transa: cublasOperation_t::CUBLAS_OP_N,
                    transb: cublasOperation_t::CUBLAS_OP_N,
                    m,
                    n: k,
                    k,
                    alpha: 1.0,
                    lda: m,
                    ldb: k,
                    beta: 0.0,
                    ldc: m,
                },
                &d_c,
                d_u,
                &mut d_cu,
            )?;
            cublas.gemm(
                GemmConfig {
                    transa: cublasOperation_t::CUBLAS_OP_N,
                    transb: cublasOperation_t::CUBLAS_OP_N,
                    m,
                    n,
                    k,
                    alpha: 1.0,
                    lda: m,
                    ldb: k,
                    beta: 0.0,
                    ldc: m,
                },
                &d_cu,
                &d_r,
                &mut d_cur,
            )?;
        }

        let element_count = (m * n) as c_int;
        let minus_one = -1.0f32;
        let (a_ptr, _a_record) = self.d_a_mat.device_ptr(stream);
        let (cur_ptr, _cur_record) = d_cur.device_ptr_mut(stream);
        let mut fnorm = 0.0f32;
        unsafe {
            cublas_sys::cublasSaxpy_v2(
                *cublas.handle(),
                element_count,
                &minus_one,
                a_ptr as *const f32,
                1,
                cur_ptr as *mut f32,
                1,
            )
            .result()?;
            cublas_sys::cublasSnrm2_v2(
                *cublas.handle(),
                element_count,
                cur_ptr as *const f32,
                1,
                &mut fnorm,
            )
            .result()?;
        }
        stream.synchronize()?;
        if !fnorm.is_finite() {
            return Err(anyhow!("CUR reconstruction error is not finite"));
        }
        Ok(fnorm)
    }

    /// Compute and evaluate the canonical fast linking matrix without a
    /// device-to-host-to-device round trip. Innovators should use this when
    /// comparing candidate index sets because the verifier uses this path for
    /// every sub-instance.
    pub fn evaluate_fast_fnorm(
        &self,
        c_idxs: &[i32],
        r_idxs: &[i32],
        module: Arc<CudaModule>,
        stream: Arc<CudaStream>,
        _prop: &cudaDeviceProp,
    ) -> Result<f32> {
        let d_u = self.fast_linking_matrix_device(c_idxs, r_idxs, &module, &stream)?;
        self.evaluate_fnorm_with_device_u(c_idxs, r_idxs, &d_u, &module, &stream)
    }

    // Sub-instance quality: round(score * QUALITY_PRECISION), where with
    // q = ||A - CUR||_F / optimal_fnorm and z = ln(max(q, 1)) / ln(target_k + 1) the score is
    // 1 / (1 + z), in (0, 1]. An empty solution (no columns and no rows) scores 0; any other
    // solution must select exactly target_k distinct, in-range columns and rows.
    conditional_pub!(
        fn evaluate_solution(
            &self,
            solution: &Solution,
            module: Arc<CudaModule>,
            stream: Arc<CudaStream>,
            prop: &cudaDeviceProp,
        ) -> Result<i32> {
            if solution.c_idxs.is_empty() && solution.r_idxs.is_empty() {
                return Ok(0);
            }
            let fnorm = self
                .evaluate_fast_fnorm(&solution.c_idxs, &solution.r_idxs, module, stream, prop)?
                as f64;
            let score = score_from_errors(fnorm, self.optimal_fnorm as f64, self.target_k)?;
            Ok((score * QUALITY_PRECISION as f64).round() as i32)
        }
    );
}

#[cfg(test)]
mod tests {
    use super::constants::{
        DESIGN_DELTA, DESIGN_SPECTRUM_A, DESIGN_SPECTRUM_PERTURBATION, GAUSSIAN_MAX_BLOCKS,
        GAUSSIAN_THREADS_PER_BLOCK, NUM_SUB_INSTANCES, TARGET_RATIO_STRATA, TRUE_RANK_STRATA,
    };
    use super::{
        aggregate_quality, gaussian_launch_config, sample_design_metadata, Challenge,
        DesignGenerationConfig, DesignSubInstanceMetadata, Solution, Track,
    };
    use std::collections::HashSet;

    /// The five design tracks, as (m, n, poly).
    const DESIGN_TRACKS: [(i32, i32, bool); 5] = [
        (2_000, 3_000, false),
        (4_000, 4_000, false),
        (2_000, 2_000, true),
        (2_000, 3_000, true),
        (8_000, 8_000, true),
    ];

    const CPU_SEEDS: [u8; 5] = [0, 1, 7, 42, 255];

    fn track(m: i32, n: i32, poly: bool) -> Track {
        Track { n, m, poly }
    }

    fn design_tracks() -> Vec<Track> {
        DESIGN_TRACKS
            .iter()
            .map(|&(m, n, poly)| track(m, n, poly))
            .collect()
    }

    fn sample_metadata_for(seed: &[u8; 32], track: &Track) -> Vec<DesignSubInstanceMetadata> {
        let config = DesignGenerationConfig {
            m: track.m,
            n: track.n,
            delta: DESIGN_DELTA,
            poly: track.poly,
            spectrum_a: DESIGN_SPECTRUM_A,
        };
        sample_design_metadata(seed, &config).unwrap()
    }

    fn config() -> DesignGenerationConfig {
        DesignGenerationConfig {
            m: 2_000,
            n: 3_000,
            delta: 10_000.0,
            poly: true,
            spectrum_a: 13.0,
        }
    }

    #[test]
    fn weights_are_target_ks_and_positive() {
        for s in CPU_SEEDS {
            let seed = [s; 32];
            for track in design_tracks() {
                let w = Challenge::sub_instance_fuel_weights(&seed, &track).unwrap();
                assert_eq!(w.len(), NUM_SUB_INSTANCES);
                assert!(w.iter().all(|&x| x >= 1));
                assert_eq!(
                    w,
                    sample_metadata_for(&seed, &track)
                        .iter()
                        .map(|m| m.target_k as u64)
                        .collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn solver_seeds_differ_from_nonce_seed_and_each_other() {
        for s in CPU_SEEDS {
            let seed = [s; 32];
            for track in design_tracks() {
                let md = sample_metadata_for(&seed, &track);
                let seeds: Vec<[u8; 32]> = md.iter().map(|m| m.solver_seed).collect();
                assert!(seeds.iter().all(|x| x != &seed));
                assert_eq!(seeds.iter().collect::<HashSet<_>>().len(), NUM_SUB_INSTANCES);
                assert_eq!(
                    seeds,
                    sample_metadata_for(&seed, &track)
                        .iter()
                        .map(|m| m.solver_seed)
                        .collect::<Vec<_>>()
                );
            }
        }
    }

    /// Reference values from cur-testbed @ 79e6f067 `sample_design_metadata`, seed [0; 32],
    /// track m=2000, n=2000, poly=true (rand 0.8.5). Per sub-instance:
    /// (target_k, true_rank, singular_indices[0..8], right_pairing[0..8],
    ///  singular_values[0..3] as f32 bits).
    const CUR_TESTBED_REFERENCE: [(i32, i32, [i32; 8], [i32; 8], [u32; 3]); NUM_SUB_INSTANCES] = [
        (50, 76, [702, 1725, 1341, 509, 1536, 304, 543, 1593], [41, 1, 38, 25, 43, 18, 40, 61], [0x3f86ba27, 0x3c696356, 0x3b6f37f4]),
        (83, 114, [853, 405, 499, 1027, 782, 765, 1627, 826], [110, 88, 30, 77, 18, 63, 2, 7], [0x3f8346f6, 0x3ce95b6b, 0x3be79760]),
        (64, 198, [1274, 1149, 979, 971, 21, 430, 1960, 66], [124, 52, 84, 81, 156, 147, 57, 165], [0x3f69b66a, 0x3d8ec577, 0x3cb107ee]),
        (104, 215, [111, 1300, 61, 1683, 1064, 472, 480, 1387], [139, 35, 73, 52, 71, 159, 180, 141], [0x3f6e90d8, 0x3dade2ed, 0x3ccd6709]),
        (135, 310, [803, 1617, 267, 1599, 298, 366, 1751, 421], [188, 74, 65, 137, 201, 91, 278, 133], [0x3f912187, 0x3e4768af, 0x3d3eb54e]),
        (61, 350, [39, 734, 295, 1252, 1397, 1211, 1656, 1796], [138, 203, 254, 95, 327, 269, 64, 275], [0x3f901f28, 0x3e55b912, 0x3d7129cc]),
        (81, 363, [1900, 1075, 813, 949, 406, 380, 1812, 298], [74, 122, 227, 24, 3, 259, 281, 242], [0x3f6036fe, 0x3e84a751, 0x3da117fe]),
        (264, 430, [277, 1339, 1103, 752, 256, 1920, 1893, 1726], [260, 89, 263, 251, 38, 67, 315, 414], [0x3f7a2d0f, 0x3ea94db4, 0x3dc3a20b]),
    ];

    #[test]
    fn solver_seed_draws_do_not_change_the_planted_design() {
        let md = sample_metadata_for(&[0u8; 32], &track(2_000, 2_000, true));
        assert_eq!(md.len(), NUM_SUB_INSTANCES);
        for (i, (got, want)) in md.iter().zip(CUR_TESTBED_REFERENCE.iter()).enumerate() {
            let (target_k, true_rank, indices, pairing, value_bits) = want;
            assert_eq!(got.target_k, *target_k, "target_k of sub-instance {}", i);
            assert_eq!(got.true_rank, *true_rank, "true_rank of sub-instance {}", i);
            assert_eq!(&got.singular_indices[0..8], indices, "singular_indices of {}", i);
            assert_eq!(&got.right_pairing[0..8], pairing, "right_pairing of {}", i);
            let bits: Vec<u32> = got.singular_values[0..3]
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(&bits[..], value_bits, "singular_values of {}", i);
        }
    }

    #[test]
    fn aggregate_quality_is_rounded_mean() {
        assert_eq!(aggregate_quality(&[1, 2, 2, 2, 2, 2, 2, 2]).unwrap(), 2);
        assert_eq!(aggregate_quality(&[0; 8]).unwrap(), 0);
        assert_eq!(aggregate_quality(&[1_000_000; 8]).unwrap(), 1_000_000);
        // Mean 0.5 rounds half up.
        assert_eq!(aggregate_quality(&[0, 0, 0, 0, 1, 1, 1, 1]).unwrap(), 1);
        assert!(aggregate_quality(&[1; 7]).is_err());
        assert!(aggregate_quality(&[-1, 0, 0, 0, 0, 0, 0, 0]).is_err());
        assert!(aggregate_quality(&[1_000_001, 0, 0, 0, 0, 0, 0, 0]).is_err());
    }

    #[test]
    fn track_parses_either_key_order() {
        let expected = track(2_000, 3_000, false);
        let a: Track = serde_json::from_str("\"n=3000,m=2000,poly=false\"").unwrap();
        let b: Track = serde_json::from_str("\"m=2000,n=3000,poly=false\"").unwrap();
        assert_eq!(a, expected);
        assert_eq!(b, expected);
        let encoded = serde_json::to_string(&expected).unwrap();
        // impl_kv_string_serde! sorts keys on output, whatever the declaration order.
        assert_eq!(encoded, "\"m=2000,n=3000,poly=false\"");
        assert_eq!(serde_json::from_str::<Track>(&encoded).unwrap(), expected);
    }

    #[test]
    fn design_sampling_is_deterministic_and_obeys_every_stratum() {
        let seed = [17u8; 32];
        let first = sample_design_metadata(&seed, &config()).unwrap();
        let second = sample_design_metadata(&seed, &config()).unwrap();
        assert_eq!(first, second);
        assert_eq!(first.len(), NUM_SUB_INSTANCES);

        let mut assigned_target_strata = HashSet::new();
        for md in first {
            let (alpha_min, alpha_max) = TRUE_RANK_STRATA[md.true_rank_stratum];
            assert!((alpha_min..=alpha_max).contains(&md.true_rank_ratio));
            let (rho_min, rho_max) = TARGET_RATIO_STRATA[md.target_ratio_stratum];
            assert!((rho_min..=rho_max).contains(&md.target_rank_ratio));
            assigned_target_strata.insert(md.target_ratio_stratum);

            assert_eq!(md.singular_indices.len(), md.true_rank as usize);
            assert_eq!(
                md.singular_indices
                    .iter()
                    .copied()
                    .collect::<HashSet<_>>()
                    .len(),
                md.true_rank as usize
            );
            assert_eq!(md.right_pairing.len(), md.true_rank as usize);
            let mut pairing = md.right_pairing.clone();
            pairing.sort_unstable();
            assert_eq!(pairing, (0..md.true_rank).collect::<Vec<_>>());
            assert_eq!(md.singular_values.len(), md.true_rank as usize);
            assert!(md.singular_values.iter().all(|value| *value > 0.0));
            let rank = md.true_rank as f32;
            let c = (-config().spectrum_a).exp() / (1.0 - (-config().spectrum_a).exp());
            for (j, value) in md.singular_values.iter().enumerate() {
                let x = j as f32 / rank;
                let base = c / (x * x + c);
                let relative = *value / base;
                assert!((1.0 - DESIGN_SPECTRUM_PERTURBATION - 1e-6
                    ..=1.0 + DESIGN_SPECTRUM_PERTURBATION + 1e-6)
                    .contains(&relative));
            }
            assert!((1..md.true_rank).contains(&md.target_k));
        }
        assert_eq!(assigned_target_strata.len(), NUM_SUB_INSTANCES);
    }

    #[test]
    fn design_sampling_rejects_invalid_generator_parameters() {
        let seed = [0u8; 32];
        let mut invalid = config();
        invalid.delta = 0.5;
        assert!(sample_design_metadata(&seed, &invalid).is_err());
        let mut invalid = config();
        invalid.m = 1;
        assert!(sample_design_metadata(&seed, &invalid).is_err());
        let mut invalid = config();
        invalid.spectrum_a = 0.0;
        assert!(sample_design_metadata(&seed, &invalid).is_err());
    }

    #[test]
    fn design_constants_match_the_eight_strata_specification() {
        assert_eq!(NUM_SUB_INSTANCES, 8);
        assert_eq!(DESIGN_DELTA, 10_000.0);
        assert_eq!(DESIGN_SPECTRUM_A, 13.0);
        assert_eq!(DESIGN_SPECTRUM_PERTURBATION, 0.15);
        assert_eq!(
            TRUE_RANK_STRATA,
            [
                (0.03, 0.055),
                (0.055, 0.08),
                (0.08, 0.105),
                (0.105, 0.13),
                (0.13, 0.155),
                (0.155, 0.18),
                (0.18, 0.20),
                (0.20, 0.22),
            ]
        );
        assert_eq!(
            TARGET_RATIO_STRATA,
            [
                (0.10, 0.19),
                (0.19, 0.28),
                (0.28, 0.37),
                (0.37, 0.46),
                (0.46, 0.55),
                (0.55, 0.64),
                (0.64, 0.72),
                (0.72, 0.80),
            ]
        );
    }

    #[test]
    fn index_only_solution_format_round_trips() {
        let solution = Solution {
            c_idxs: vec![1, 4],
            r_idxs: vec![2, 5],
        };
        let encoded = serde_json::to_string(&solution).unwrap();
        let decoded: Solution = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded.c_idxs, solution.c_idxs);
        assert_eq!(decoded.r_idxs, solution.r_idxs);
        let empty = Solution::new();
        assert!(empty.c_idxs.is_empty() && empty.r_idxs.is_empty());
    }

    #[test]
    fn philox_launch_covers_small_inputs_and_caps_large_grids() {
        let one_batch = gaussian_launch_config(4 * GAUSSIAN_THREADS_PER_BLOCK as usize);
        assert_eq!(one_batch.grid_dim, (1, 1, 1));
        assert_eq!(one_batch.block_dim, (GAUSSIAN_THREADS_PER_BLOCK, 1, 1));

        let two_batches = gaussian_launch_config(4 * GAUSSIAN_THREADS_PER_BLOCK as usize + 1);
        assert_eq!(two_batches.grid_dim, (2, 1, 1));

        let large = gaussian_launch_config(usize::MAX / 2);
        assert_eq!(large.grid_dim, (GAUSSIAN_MAX_BLOCKS, 1, 1));
    }

    // ---- GPU tests: run with `CUR_TEST_PTX=<ptx> cargo test ... -- --include-ignored` ----

    mod gpu {
        use super::super::{Challenge, Solution, Track};
        use super::{design_tracks, sample_metadata_for, track};
        use cudarc::{
            driver::{CudaContext, CudaModule, CudaStream},
            nvrtc::Ptx,
            runtime::{result::device::get_device_prop, sys::cudaDeviceProp},
        };
        use std::sync::{Arc, Mutex, MutexGuard};

        /// GPU tests run one at a time, so the 8000 x 8000 track never shares the T4.
        static GPU_LOCK: Mutex<()> = Mutex::new(());

        struct Gpu {
            _guard: MutexGuard<'static, ()>,
            module: Arc<CudaModule>,
            stream: Arc<CudaStream>,
            prop: cudaDeviceProp,
        }

        fn gpu() -> Gpu {
            let guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let path = std::env::var("CUR_TEST_PTX")
                .expect("set CUR_TEST_PTX to a PTX built from cur_decomposition/kernels.cu");
            let ctx = CudaContext::new(0).unwrap();
            let module = ctx.load_module(Ptx::from_file(path)).unwrap();
            let stream = ctx.default_stream();
            let prop = get_device_prop(0).unwrap();
            Gpu {
                _guard: guard,
                module,
                stream,
                prop,
            }
        }

        fn generate(g: &Gpu, seed: &[u8; 32], t: &Track, indices: &[usize]) -> Vec<Challenge> {
            Challenge::generate_sub_instances(
                seed,
                t,
                indices,
                g.module.clone(),
                g.stream.clone(),
                &g.prop,
            )
            .unwrap()
        }

        fn all() -> Vec<usize> {
            (0..8).collect::<Vec<usize>>()
        }

        fn evaluate(g: &Gpu, c: &Challenge, s: &Solution) -> anyhow::Result<i32> {
            c.evaluate_solution(s, g.module.clone(), g.stream.clone(), &g.prop)
        }

        #[test]
        #[ignore]
        fn challenge_seed_is_solver_seed() {
            let g = gpu();
            let seed = [0u8; 32];
            let t = track(2_000, 2_000, true);
            let cs = generate(&g, &seed, &t, &all());
            let md = sample_metadata_for(&seed, &t);
            assert_eq!(cs.len(), 8);
            for i in 0..8 {
                assert_eq!(cs[i].seed, md[i].solver_seed, "sub-instance {}", i);
                assert_ne!(cs[i].seed, seed, "sub-instance {}", i);
            }
        }

        #[test]
        #[ignore]
        fn generate_subset_matches_full() {
            let g = gpu();
            for s in 0..3u8 {
                let seed = [s; 32];
                for t in design_tracks() {
                    let full = generate(&g, &seed, &t, &all());
                    assert_eq!(full.len(), 8);
                    for i in 0..8 {
                        let single = generate(&g, &seed, &t, &[i]);
                        assert_eq!(single.len(), 1);
                        let (a, b) = (&single[0], &full[i]);
                        let ctx = format!("seed {} track {:?} sub-instance {}", s, t, i);
                        assert_eq!((a.m, a.n, a.target_k), (b.m, b.n, b.target_k), "{}", ctx);
                        assert_eq!(a.seed, b.seed, "{}", ctx);
                        assert_eq!(
                            a.optimal_fnorm().to_bits(),
                            b.optimal_fnorm().to_bits(),
                            "{}",
                            ctx
                        );
                        let ha = g.stream.memcpy_dtov(&a.d_a_mat).unwrap();
                        let hb = g.stream.memcpy_dtov(&b.d_a_mat).unwrap();
                        assert_eq!(ha.len(), (a.m * a.n) as usize, "{}", ctx);
                        assert_eq!(ha.len(), hb.len(), "{}", ctx);
                        let first_diff = ha
                            .iter()
                            .zip(hb.iter())
                            .position(|(x, y)| x.to_bits() != y.to_bits());
                        assert_eq!(first_diff, None, "d_a_mat differs: {}", ctx);
                    }
                }
            }
        }

        #[test]
        #[ignore]
        fn generate_subset_follows_requested_order() {
            let g = gpu();
            let seed = [3u8; 32];
            let t = track(2_000, 2_000, true);
            let md = sample_metadata_for(&seed, &t);
            let cs = generate(&g, &seed, &t, &[5, 2]);
            assert_eq!(cs.len(), 2);
            assert_eq!(cs[0].seed, md[5].solver_seed);
            assert_eq!(cs[1].seed, md[2].solver_seed);
            assert_eq!(cs[0].target_k, md[5].target_k);
            assert_eq!(cs[1].target_k, md[2].target_k);
        }

        #[test]
        #[ignore]
        fn empty_solution_scores_zero() {
            let g = gpu();
            let cs = generate(&g, &[0u8; 32], &track(2_000, 2_000, true), &[0]);
            assert_eq!(evaluate(&g, &cs[0], &Solution::new()).unwrap(), 0);
        }

        #[test]
        #[ignore]
        fn malformed_solutions_rejected() {
            let g = gpu();
            let cs = generate(&g, &[0u8; 32], &track(2_000, 2_000, true), &[0]);
            let c = &cs[0];
            let k = c.target_k;
            let good: Vec<i32> = (0..k).collect();

            let short_columns = Solution {
                c_idxs: (0..k - 1).collect(),
                r_idxs: good.clone(),
            };
            assert!(evaluate(&g, c, &short_columns).is_err(), "k-1 columns");

            let mut rows = good.clone();
            rows[0] = c.m;
            let out_of_range_row = Solution {
                c_idxs: good.clone(),
                r_idxs: rows,
            };
            assert!(evaluate(&g, c, &out_of_range_row).is_err(), "row index m");

            let mut columns = good.clone();
            columns[1] = columns[0];
            let duplicate_column = Solution {
                c_idxs: columns,
                r_idxs: good.clone(),
            };
            assert!(evaluate(&g, c, &duplicate_column).is_err(), "duplicate column");

            let empty_columns = Solution {
                c_idxs: Vec::new(),
                r_idxs: good.clone(),
            };
            assert!(evaluate(&g, c, &empty_columns).is_err(), "empty columns");
        }

        #[test]
        #[ignore]
        fn valid_solution_scores_in_range() {
            let g = gpu();
            let cs = generate(&g, &[0u8; 32], &track(2_000, 2_000, true), &all());
            for (i, c) in cs.iter().enumerate() {
                let idxs: Vec<i32> = (0..c.target_k).collect();
                let solution = Solution {
                    c_idxs: idxs.clone(),
                    r_idxs: idxs,
                };
                let q = evaluate(&g, c, &solution).unwrap();
                assert!((1..=1_000_000).contains(&q), "sub-instance {} quality {}", i, q);
            }
        }

        #[test]
        #[ignore]
        fn generate_rejects_bad_indices() {
            let g = gpu();
            let seed = [0u8; 32];
            let t = track(2_000, 2_000, true);
            for bad in [&[][..], &[8][..], &[1, 1][..]] {
                let r = Challenge::generate_sub_instances(
                    &seed,
                    &t,
                    bad,
                    g.module.clone(),
                    g.stream.clone(),
                    &g.prop,
                );
                assert!(r.is_err(), "indices {:?}", bad);
            }
        }
    }
}
