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
