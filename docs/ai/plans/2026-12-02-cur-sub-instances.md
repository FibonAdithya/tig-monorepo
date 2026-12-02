# c009 CUR with per-sub-instance fuel caps — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port CUR decomposition to the standard challenge layout as c009, and add a generic
"instance = list of sub-instances" path to `tig-runtime` and `tig-verifier`. Each sub-instance gets its
own fuel cap and runs in its own child process, so a timeout in one sub-instance leaves the others
untouched.

**Architecture:**
- c001–c008 keep the existing `dispatch_challenge!(cNNN, cpu|gpu)` code unchanged.
- c009 uses a new `sub_instances` dispatch arm:
  - the parent splits `fuel_budget` by the challenge's weights;
  - it re-runs `tig-runtime` once per sub-instance (hidden `--sub-instance` flags);
  - it merges the children's records into the usual `<nonce>.json`.
- The verifier generates all sub-instances, scores each one and aggregates.
- The pure logic (cap split, outcome resolution, merge, child arguments) lives in
  `tig-runtime/src/sub_instances.rs` and is unit-tested without a GPU.

**Tech Stack:** Rust (workspace `tig-monorepo`, edition 2021), cudarc fork
`tig-foundation/cudarc@runtime-fuel/cudnn-cublas` (cuBLAS, cuSOLVER), CUDA 12.6.3, the TIG fuel-instrumented
LLVM toolchain inside the dev image, Python 3 for the acceptance and regression scripts.

**Spec:** `docs/ai/specs/2026-12-02-cur-sub-instances-design.md` (approved 2026-12-02, commit `17709563`).
Read it before starting. Section numbers below (§N) refer to it.

**Revised 2026-12-02 after review:** CPU and GPU signatures start from different seed halves;
solver seeds come from the generator RNG (no blake3); `split_fuel` below-N test checks the exact
caps; Task 6 states what `gpu_overlimit_save_rejected` does not cover; Task 8 measures unmetered GPU
work. Re-audited the same day: sync sends ≤100,000-character chunks (128 KiB per-argument limit),
Task 1 GPU tests load a PTX named by `CUR_TEST_PTX`, `aggregate_quality` uses integer rounding,
`split_fuel` covers an overflowing weight sum, child reaping handles a parent that dies before `prctl`.

## Global Constraints

- Challenge ID **c009**, name `cur_decomposition`. Branch `cur-challenge` (local). **Never push.** The
  `fork` remote is configured, but publishing waits for the owner after everything is verified.
- **c001–c008 must stay byte-identical:** same `OutputData` JSON from `tig-runtime` and the same
  `tig-verifier` stdout and exit code (§2 anti-goals). Do not edit their modules, and do not edit the
  existing `dispatch_challenge!` arms or the single-path code in either `main.rs`.
- No changes to `tig-protocol`, `tig-structs`, `tig-utils`, the LLVM pass, cudarc, the slave's
  `main.py`, `method_verification.py`, or any public CLI flag.
- **GPU fuel limit:** the PTX immediate `0xdeadbeefdeadbeef` is replaced by `cap_i * 20`, formatted
  `0x{:016x}`. Keep `gpu_fuel_scale = 20`.
- **Fuel caps:** `cap_i = floor(budget * w_i / Σw)` computed in `u128`, with the remainder added to
  the last cap, so `Σ cap_i == budget`. Weights must be ≥ 1, and an empty weight list is an error.
- **Signatures and fuel:**
  - Child `i` sets CPU `__runtime_signature = c_i` and launches `initialize_kernel(g_i)`, where
    `c_i = u64::from_be_bytes(seed[0..8]) ^ (i as u64)` and
    `g_i = u64::from_be_bytes(seed[8..16]) ^ (i as u64)`. CPU and GPU start from different values,
    as in the single path; both signatures are `initial XOR block hashes`, so equal starting values
    would cancel.
  - The record's signature is `gpu_sig ^ cpu_sig`. With no instrumented work it equals
    `s_i = c_i ^ g_i`.
  - The combined signature is `u64::from_be_bytes(seed[0..8]) ^ XOR_i sig_i`.
  - The combined fuel is `Σ_i min(fuel_i, cap_i + 1)`.
- **Timeouts:**
  - Child exit 87 or 83 means timed out: keep the last accepted record, or use an empty solution with
    `sig = s_i` if there is none. Fuel is `cap_i + 1`.
  - Exit 0 requires a record with `complete = true`.
  - Anything else fails the nonce: the parent exits 84 and writes no output file.
- **Solver seed:** follow the other challenges (`2703c9af`, `seed: rng.gen()`). At the end of
  `sample_design_metadata`, after all eight sub-instances are sampled, draw
  `solver_seed = rng.gen::<[u8; 32]>()` eight times from the same `StdRng`, in index order, and store
  each in its `DesignSubInstanceMetadata`. Drawing after everything else keeps the planted matrices
  identical to cur-testbed. No new dependency.
- **Fuel metering is not changed** (owner decision, 2026-12-02): cuSOLVER stays uncharged and cuBLAS
  calls other than `Sgemm` stay at a flat 5. Do not add bans or wrappers. Task 8 measures the gap.
- **Placeholder fuel weight:** `w_i = target_k_i`. Do not change it without the owner's approval (Task 8).
- **Dev environment:** image `ghcr.io/tig-foundation/tig-monorepo/hypergraph/dev:0.0.8`
  (CUDA 12.6.3, cuDNN 9.5.1, TIG LLVM, nightly-2025-02-10), run with `-e CHALLENGE=cur_decomposition`
  and the repo mounted at `/workspace`. No `cur_decomposition/dev` image exists upstream.
  - Prepend `/workspace/tig-binary/scripts:/workspace/scripts` to `PATH` inside the container, so the
    branch's `build_algorithm` is used.
- **GPU host:** `ssh tig-gpu` (EC2 g4dn.2xlarge, Tesla T4 16 GB, docker plus the NVIDIA runtime,
  `/data` = instance store).
  - Code reaches the box only as git bundles sent base64-inline in the ssh command and checked by
    sha256. Piping over ssh stdin has delivered 0 bytes before.
  - Never `scp` or `rsync`.
- **Git:** stage explicit paths only, run `git status --short` before every commit, and end every
  commit message with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- **Long runs** (image pulls, release builds, the regression sweep) go in the background with output
  redirected to a log file. Kill only by captured PID, never `pkill`.
- Every number in a report is labelled MEASURED (command shown) or `ESTIMATE (unverified)`.

## Review Focus

1. **`--fuel` smaller than the number of sub-instances** (e.g. `--fuel 5`): caps of 0. Every
   sub-instance times out immediately, the parent exits 0, and `<nonce>.json` holds 8 empty
   solutions. Tests: Task 3 (`split_fuel` with budget < N), Task 6 (`--fuel 5` end to end).
2. **A child killed by a signal** (OOM killer on 8000² on a 16 GB T4, segfault, abort): the whole
   nonce fails with exit 84, no `<nonce>.json`, and no child left running. Tests: Task 3
   (`resolve_signal_fails_nonce`), Task 6 (probe `mode=abort`).
3. **Two nonces running at once into the same `--output` folder**, as the slave does: each gets a
   correct `<nonce>.json`, record files don't collide, and no temp files are left behind. Test:
   Task 6 (`concurrent_nonces_same_output`).
4. **A non-default `--gpu`, or no `--gpu` on a multi-GPU box:** every child must use the GPU the
   parent chose (`nonce % num_gpus` when unset), not compute its own. Test: Task 3
   (`child_args_carry_gpu_and_flags`).
5. **Hyperparameters JSON with spaces, quotes or unicode** reaching the child unchanged. Children are
   spawned with an argument vector, never a shell string. Test: Task 3
   (`child_args_preserve_hyperparameters`).

---

## File structure

| File | Task | Responsibility |
|---|---|---|
| `tig-challenges/src/cur_decomposition/mod.rs` | 1 | `Track`, `Solution`, `Challenge`; generation (`generate_sub_instances`), weights, evaluation, `aggregate_quality`; solver seeds drawn in `sample_design_metadata` |
| `tig-challenges/src/cur_decomposition/constants.rs` | 1 | `NUM_SUB_INSTANCES = 8`, `DESIGN_DELTA`, `DESIGN_SPECTRUM_A` (= `L` = 13.0), `DESIGN_SPECTRUM_PERTURBATION` = 0.15, the two strata tables, kernel launch constants |
| `tig-challenges/src/cur_decomposition/scoring.rs` | 1 | `score_from_errors` (moved from the crate-root `cur_decomposition_scoring.rs`) |
| `tig-challenges/src/cur_decomposition/kernels.cu` | 1 | ported unchanged from cur-testbed |
| `tig-challenges/src/cur_decomposition/README.md` | 1 | challenge description, from cur-testbed `OVERVIEW.md` and `docs/cur.tex` |
| `tig-challenges/src/lib.rs`, `tig-challenges/Cargo.toml` | 1 | register c009 |
| `tig-algorithms/src/cur_decomposition/{mod.rs,template.rs,template.cu,template.md}` | 2 | algorithm list and template |
| `tig-algorithms/src/cur_decomposition/{simple_rand,sketchy}/` | 2 | ported algorithms |
| `tig-algorithms/src/cur_decomposition/runtime_probe/{mod.rs,kernels.cu,README.md}` | 2 | test-only algorithm driven by hyperparameters (my call: kept in-tree so runtime tests can rebuild it) |
| `tig-algorithms/advances/cur_decomposition/.gitkeep` | 2 | standard layout |
| `tig-algorithms/{Cargo.toml,src/lib.rs}`, `tig-binary/{Cargo.toml,scripts/build_algorithm}`, `scripts/test_algorithm`, `.github/workflows/build_algorithm.yml`, `tig-benchmarker/slave.yml` | 2 | registration and tooling |
| `tig-runtime/src/sub_instances.rs` | 3 | pure logic: `split_fuel`, `SubInstanceRecord`, record I/O, `resolve_sub_instance`, `combine`, `child_args` |
| `tig-verifier/src/main.rs`, `tig-verifier/Cargo.toml` | 4 | c009 `sub_instances` arm |
| `tig-runtime/src/main.rs`, `tig-runtime/Cargo.toml` | 5 | hidden flags, c009 parent and child wiring |
| `tig-runtime/tests/sub_instances_acceptance.py` | 6 | end-to-end tests on tig-gpu |
| `tig-runtime/tests/regression_single_path.py` | 7 | c001–c008 byte-identical check |
| `docs/ai/reports/2026-12-cur-calibration.html` | 8 | measurements and calibration proposal |

---

### Task 0: GPU dev environment and sync

**Files:** none in the repo. Local only: `.superpowers/sdd/sync-tig-gpu.sh`, plus `.superpowers/` added
to `.git/info/exclude`.

**Interfaces:**
- Produces: `sync-tig-gpu.sh`, which makes `/data/tig-monorepo` on tig-gpu match local `cur-challenge`
  HEAD; and a working container command used by every later task:
  `ssh tig-gpu 'docker run --rm --gpus all -e CHALLENGE=cur_decomposition -v /data/tig-monorepo:/workspace -v /data/cargo-registry:/root/.cargo/registry -v /data/cargo-git:/root/.cargo/git -w /workspace ghcr.io/tig-foundation/tig-monorepo/hypergraph/dev:0.0.8 bash -lc "export PATH=/workspace/tig-binary/scripts:/workspace/scripts:\$PATH; <cmd>"'`
  (written `DEV <cmd>` below).
  - The container runs as root and writes root-owned files into `/data/tig-monorepo` (`target/`,
    `tig-algorithms/lib/`, `entry_point.rs`). Those break the next `git checkout -f` that
    `sync-tig-gpu.sh` runs as `ec2-user`. So every `DEV` invocation ends with
    `; rc=$?; chown -R 1000:1000 /workspace /root/.cargo/registry /root/.cargo/git; exit $rc`. `ec2-user` is uid
    1000; check with `ssh tig-gpu id -u`.
  - These generated files are not gitignored: `tig-algorithms/lib/`, `export_symbols.map`,
    `output.map` and `tig-binary/src/entry_point.rs`. Add them to `.git/info/exclude` locally and on
    the box. Never stage them.

- [ ] **Step 1:** On tig-gpu, clone the public base in the background:
  `git clone --branch blank_slate https://github.com/tig-foundation/tig-monorepo.git /data/tig-monorepo`.
  Then pull `hypergraph/dev:0.0.8`, logging to `/data/pull.log`.
  Expected: `git -C /data/tig-monorepo rev-parse HEAD` = `8732c632…`, and `docker images` lists the image.
- [ ] **Step 2:** Write `sync-tig-gpu.sh`. It runs `git bundle create` for `<remote HEAD>..cur-challenge`,
  base64-encodes it, and sends it in chunks of at most 100,000 base64 characters, one ssh call per
  chunk, each appending to `/data/sync.b64` on the box (the first call truncates it). Linux limits one
  argument to 128 KiB (`MAX_ARG_STRLEN`), and the whole ssh command is one argument: measured on the
  laptop, a 140,000-byte argument fails with "argument list too long" and 120,000 bytes works. After the
  last chunk, decode on the box, compare its sha256 with the local bundle's, abort on mismatch, then run
  `git fetch <bundle> cur-challenge:cur-challenge && git checkout -f cur-challenge`.
- [ ] **Step 3:** Run the sync. Expected: remote `git rev-parse HEAD` equals local `17709563` or later,
  and the script prints matching sha256 values.
- [ ] **Step 4:** Smoke test: `DEV "nvidia-smi -L && nvcc --version | tail -1 && cargo --version"`.
  Expected: `Tesla T4`, `release 12.6`, a nightly-2025-02-10 cargo.

### Task 1: CUR challenge module (tig-challenges)

**Files:**
- Create: the five files under `tig-challenges/src/cur_decomposition/` listed in the file table.
  Source: cur-testbed @ `79e6f067` (`~/TIG/tig-worktrees/cur-testbed`).
- Modify: `tig-challenges/src/lib.rs`, adding `#[cfg(feature = "c009")] pub mod cur_decomposition;`
  and `pub use cur_decomposition as c009;`. **No crate-root scoring module.**
- Modify: `tig-challenges/Cargo.toml`, adding
  `c009 = ["cudarc", "cudarc/cublas", "cudarc/cusolver"]` and `cur_decomposition = ["c009"]`.
- Test: `#[cfg(test)] mod tests` in `mod.rs`.

**Interfaces:**
- Produces, in `tig_challenges::c009`:
  - `Track { m: i32, n: i32, poly: bool }`, serde form `m=..,n=..,poly=..`.
  - `Solution { c_idxs: Vec<i32>, r_idxs: Vec<i32> }` and `Solution::new()`.
  - `Challenge { pub seed: [u8; 32], pub m: i32, pub n: i32, pub target_k: i32, pub d_a_mat: CudaSlice<f32>, optimal_fnorm: f32 }`.
  - `pub const NUM_SUB_INSTANCES: usize = 8`.
  - `conditional_pub!(fn Challenge::sub_instance_fuel_weights(seed: &[u8; 32], track: &Track) -> Result<Vec<u64>>)`:
    CPU-only, in sub-instance order, `w_i = target_k_i as u64`.
  - `conditional_pub!(fn Challenge::generate_sub_instances(seed: &[u8; 32], track: &Track, indices: &[usize], module: Arc<CudaModule>, stream: Arc<CudaStream>, prop: &cudaDeviceProp) -> Result<Vec<Challenge>>)`:
    returns challenges in the order of `indices`. Err on an empty `indices`, an index ≥ 8, or a duplicate.
  - `conditional_pub!(fn Challenge::evaluate_solution(&self, solution: &Solution, module, stream, prop) -> Result<i32>)`:
    `round(score * QUALITY_PRECISION)`. Both index lists empty gives `Ok(0)`.
  - `conditional_pub!(fn aggregate_quality(sub_qualities: &[i32]) -> Result<i32>)`: Err unless the
    length is 8 and every value is in `0..=QUALITY_PRECISION`; otherwise `(sum + 4) / 8` with the sum
    in `i64` (integer round-half-up, no floats).
  - `conditional_pub!(fn Challenge::optimal_fnorm(&self) -> f32)`.
  - `pub fn Challenge::evaluate_fast_fnorm(...)` and `pub fn Challenge::fast_linking_matrix(...)`, unchanged.
  - `DesignSubInstanceMetadata` (private) gains `solver_seed: [u8; 32]`, filled as in Global
    Constraints.

- [ ] **Step 1: Write the CPU tests** (they fail because the module doesn't exist yet):

```rust
#[test] fn weights_are_target_ks_and_positive() {
    // for 5 seeds x the 5 design tracks (m,n,poly) = (2000,3000,F),(4000,4000,F),(2000,2000,T),(2000,3000,T),(8000,8000,T):
    let w = Challenge::sub_instance_fuel_weights(&seed, &track).unwrap();
    assert_eq!(w.len(), NUM_SUB_INSTANCES);
    assert!(w.iter().all(|&x| x >= 1));
    assert_eq!(w, sample_metadata_for(&seed, &track).iter().map(|m| m.target_k as u64).collect::<Vec<_>>());
}
#[test] fn solver_seeds_differ_from_nonce_seed_and_each_other() {
    // for 5 seeds x the 5 design tracks:
    let md = sample_metadata_for(&seed, &track);
    let s: Vec<_> = md.iter().map(|m| m.solver_seed).collect();
    assert!(s.iter().all(|x| x != &seed));                         // catches: nonce seed stored unchanged
    assert_eq!(s.iter().collect::<HashSet<_>>().len(), 8);         // catches: one draw reused for all eight
    assert_eq!(s, sample_metadata_for(&seed, &track).iter().map(|m| m.solver_seed).collect::<Vec<_>>()); // catches: nondeterminism
}
#[test] fn solver_seed_draws_do_not_change_the_planted_design() {
    // For seed [0; 32], track (2000,2000,T): the target_k, true_rank and the first 8 singular_indices
    // of every sub-instance equal the values cur-testbed @ 79e6f067 produces. Hard-code them, read
    // from a scratch run of cur-testbed's sample_design_metadata (not committed).
    // catches: solver seeds drawn before or between the metadata draws
}
#[test] fn aggregate_quality_is_rounded_mean() {
    assert_eq!(aggregate_quality(&[1, 2, 2, 2, 2, 2, 2, 2]).unwrap(), 2);   // 15/8 = 1.875 -> 2
    assert_eq!(aggregate_quality(&[0; 8]).unwrap(), 0);
    assert_eq!(aggregate_quality(&[1_000_000; 8]).unwrap(), 1_000_000);
    assert!(aggregate_quality(&[1; 7]).is_err());                           // wrong length
    assert!(aggregate_quality(&[-1, 0, 0, 0, 0, 0, 0, 0]).is_err());        // out of [0, QUALITY_PRECISION]
}
```

  `sample_metadata_for(seed, track)` is a test-local helper. It builds the private generation config
  from the track (`DESIGN_DELTA`, `DESIGN_SPECTRUM_A`) and calls the private `sample_design_metadata`.
  Also port the cur-testbed `design_tests` that survive: deterministic sampling and strata,
  invalid-parameter rejection, constants matching the strata, `Solution` round trip, Philox launch
  config. Drop `official_tracks_match_the_design_document`, since `TRACKS` is deleted.
- [ ] **Step 2: Run:** `DEV "cargo test -p tig-challenges --features c009 --lib"`. Expected: compile failure.
- [ ] **Step 3: Port the module** to the interface above.
  - Delete `TRACKS`, `generate_single_instance`, `generate_independent_instances`, every
    `*Timings` struct, `Instant` and `milliseconds`, and `evaluate_fnorm_with_linking_matrix`
    unless an algorithm being ported uses it (check `sketchy` and `simple_rand`).
  - Make `DesignGenerationConfig`, `DesignSubInstanceMetadata` and `sample_design_metadata` private,
    or `conditional_pub!` where they are functions.
  - `generate_sub_instances` comes from `generate_design_instance`. It samples metadata for all 8
    sub-instances (so the RNG stream is identical), builds both bases once, and runs extraction,
    scaling and GEMM only for the requested indices.
  - Set `Challenge.seed = metadata[i].solver_seed`.
- [ ] **Step 4: Run** the Step 2 command. Expected: all CPU tests pass.
- [ ] **Step 5: Write the GPU tests**, marked `#[ignore]` so CPU-only runs skip them. "Seed s" means
  `[s as u8; 32]`; "every design track" means all five, and all fit a 16 GB T4.
  - **Kernel module:** the GPU tests load the challenge kernels from the PTX file named by the
    environment variable `CUR_TEST_PTX`, read with
    `std::env::var("CUR_TEST_PTX").expect("set CUR_TEST_PTX to a PTX built from cur_decomposition/kernels.cu")`,
    so an unset variable fails the test instead of skipping it. `build_ptx` cannot be used here: it
    requires an algorithm `.cu`, and the algorithms arrive in Task 2. cur-testbed has no GPU unit
    tests (its smoke example takes the PTX path as an argument).
  - `challenge_seed_is_solver_seed` (§6 test 10, on the generator itself): for seed 0 and track
    `m=2000,n=2000,poly=true`, with `cs = generate_sub_instances(&seed, &t, &[0..8])`:
    `cs[i].seed == sample_metadata_for(&seed, &t)[i].solver_seed` and `cs[i].seed != seed` for every
    `i`. *Catches:* `generate_sub_instances` still assigning `seed: *seed`. The CPU seed tests cannot
    catch this.
  - `generate_subset_matches_full` (§6 test 7): for seeds 0–2 and each design track that fits a T4,
    and for each `i`, `generate_sub_instances(&[i])[0]` equals `generate_sub_instances(&[0..8])[i]`:
    the same `m`, `n`, `target_k`, the same `optimal_fnorm` bits, and `d_a_mat` copied to the host
    and compared bitwise.
  - `empty_solution_scores_zero`: `evaluate_solution(&Solution::new())` returns `Ok(0)`.
  - `malformed_solutions_rejected` (§6 test 9): k−1 columns, an out-of-range row, a duplicate column,
    and empty columns with non-empty rows are each `Err`.
  - `valid_solution_scores_in_range`: indices `0..k` score in `1..=1_000_000`.
- [ ] **Step 6: Build the test PTX and run.** On tig-gpu, after syncing:
  `DEV "nvcc -ptx tig-challenges/src/cur_decomposition/kernels.cu -o target/cur_test.ptx -arch compute_70 -code sm_70 --use_fast_math -dopt=on && CUR_TEST_PTX=/workspace/target/cur_test.ptx cargo test -p tig-challenges --features c009 --lib -- --include-ignored"`.
  The nvcc flags are the ones `build_ptx` uses, so generation matches what production PTX produces
  (`--use_fast_math` changes float results). Expected: all pass.
- [ ] **Step 7: Mutation check.** Make each change in turn, confirm the named test fails, then restore:
  - generate the subset with a fresh RNG draw per index → `generate_subset_matches_full`;
  - store `*seed` as every `solver_seed` → `solver_seeds_differ_from_nonce_seed_and_each_other`;
  - draw the solver seed inside the per-sub-instance loop → `solver_seed_draws_do_not_change_the_planted_design`;
  - set `seed: *nonce_seed` in `generate_sub_instances` → `challenge_seed_is_solver_seed`;
  - remove the empty-solution branch → `empty_solution_scores_zero`;
  - truncate instead of rounding in `aggregate_quality` → `aggregate_quality_is_rounded_mean`.
- [ ] **Step 8: Commit** `tig-challenges/src/cur_decomposition/`, `tig-challenges/src/lib.rs` and
  `tig-challenges/Cargo.toml` with the message `feat(c009): CUR challenge in standard layout with sub-instance API`.

### Task 2: Algorithms, probe, and tooling registration

**Files:**
- Create: everything under `tig-algorithms/src/cur_decomposition/` and
  `tig-algorithms/advances/cur_decomposition/.gitkeep` from the file table.
  - `mod.rs` follows `tig-algorithms/src/knapsack/mod.rs` (placeholders `// c009_a001` … `// c009_a999`)
    plus `pub mod simple_rand; pub mod sketchy; pub mod runtime_probe;`.
- Modify: `tig-algorithms/Cargo.toml` (`c009 = ["cudarc", "tig-challenges/c009"]`, `cur_decomposition = ["c009"]`)
  and `tig-algorithms/src/lib.rs` (same pattern as c006).
- Modify: `tig-binary/Cargo.toml` (`c009 = ["cuda", "tig-algorithms/c009", "tig-challenges/c009"]`,
  `cur_decomposition = ["c009"]`) and `tig-binary/scripts/build_algorithm` (a `cur_decomposition)`
  case running `build_so` and `build_ptx`, plus the name in the error message).
- Modify: `scripts/test_algorithm` (`"cur_decomposition": "c009"`), `.github/workflows/build_algorithm.yml`
  (`cur_decomposition/*` and `test/cur_decomposition/*`, alongside the existing challenge patterns),
  and `tig-benchmarker/slave.yml` (a `cur_decomposition` service copied from the GPU services, image
  `ghcr.io/tig-foundation/tig-monorepo/cur_decomposition/runtime:${VERSION}`).

**Interfaces:**
- Consumes: the Task 1 public API (`Challenge` fields, `evaluate_fast_fnorm`, `Solution`).
- Produces: buildable algorithms `simple_rand`, `sketchy` and `runtime_probe`.

`runtime_probe` behaviour, set by `hyperparameters = {"mode": <str>, "target_k": <i32, optional>}`.
Modes other than `save_only` apply only to sub-instances whose `challenge.target_k == target_k`, or to
every sub-instance when `target_k` is absent. Other sub-instances behave like `save_only`.

| mode | behaviour |
|---|---|
| `save_only` | save `c_idxs = r_idxs = 0..k`, then return `Ok(())` |
| `cpu_burn` | save `0..k`, then loop forever on integer arithmetic wrapped in `std::hint::black_box` (ends in exit 87) |
| `cpu_burn_nosave` | the same loop with no save |
| `gpu_burn_then_save` | save `0..k` ("A"); launch `probe_spin_kernel` on the stream until a launch returns `Err` (TIG out of fuel); then save `c_idxs = r_idxs = 1..=k` ("B") and return |
| `abort` | `std::process::abort()` |

- [ ] **Step 1: Port** `template.*`, `simple_rand` and `sketchy`. They must compile against the
  Task 1 API, which has no `optimal_fnorm` (hidden) and uses the derived seed (still `[u8; 32]`, so
  no change is expected).
- [ ] **Step 2: Write `runtime_probe`** per the table. `kernels.cu` has
  `extern "C" __global__ void probe_spin_kernel(unsigned long long iters, float* sink)`.
- [ ] **Step 3: Sync and build:** `DEV "build_algorithm simple_rand && build_algorithm sketchy && build_algorithm runtime_probe"`.
  Expected: `tig-algorithms/lib/cur_decomposition/amd64/{simple_rand,sketchy,runtime_probe}.so` and
  `…/ptx/*.ptx` exist. **Do not commit `tig-algorithms/lib/`.** Add it to `.git/info/exclude` if
  `git status` shows it.
- [ ] **Step 4: `hide_verification` check** (§6 test 8). Temporarily add `let _ = challenge.optimal_fnorm();`
  to `runtime_probe`, run `DEV "cargo check -p tig-algorithms --features c009"`, and expect error
  E0624 ("private"). Revert, re-run, and expect success.
- [ ] **Step 5: Commit** the explicit paths above with the message
  `feat(c009): CUR algorithms (simple_rand, sketchy, runtime_probe) and tooling registration`.

### Task 3: Sub-instance pure logic (tig-runtime)

**Files:**
- Create: `tig-runtime/src/sub_instances.rs` (with `#[cfg(test)] mod tests`).
- Modify: `tig-runtime/src/main.rs` (only `mod sub_instances;`).

**Interfaces (produced, used by Task 5):**

```rust
pub const EXIT_OUT_OF_FUEL: i32 = 87;
pub const EXIT_OUT_OF_MEMORY: i32 = 83;
pub fn split_fuel(budget: u64, weights: &[u64]) -> anyhow::Result<Vec<u64>>;
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct SubInstanceRecord { pub solution: String /* serde_json of one Solution */, pub fuel_consumed: u64,
                               pub runtime_signature: u64, pub complete: bool }
pub fn initial_signatures(seed: &[u8; 32], sub_index: usize) -> (u64, u64);    // (c_i, g_i); s_i = c_i ^ g_i
pub fn write_record_atomic(path: &Path, record: &SubInstanceRecord) -> anyhow::Result<()>;  // tmp file + rename
pub fn read_record(path: &Path) -> anyhow::Result<Option<SubInstanceRecord>>;              // None if absent, Err if corrupt
pub enum ChildExit { Code(i32), Signal }
pub fn resolve_sub_instance(exit: ChildExit, record: Option<SubInstanceRecord>, cap: u64,
                            initial_signature: u64, empty_solution: &str) -> anyhow::Result<SubInstanceRecord>;
pub fn combine(seed: &[u8; 32], caps: &[u64], resolved: &[SubInstanceRecord]) -> (String, u64, u64); // (solution JSON array, fuel, signature)
pub struct ChildSpec<'a> { pub settings: &'a str, pub rand_hash: &'a str, pub nonce: u64, pub binary: &'a Path,
                           pub ptx: &'a Path, pub hyperparameters: Option<&'a str>, pub gpu: usize,
                           pub sub_index: usize, pub cap: u64, pub record_path: &'a Path }
pub fn child_args(spec: &ChildSpec) -> Vec<OsString>;  // positional args, then --ptx --gpu [--hyperparameters] --sub-instance --sub-fuel --sub-output
```

- [ ] **Step 1: Write the failing tests:**

```rust
#[test] fn split_sums_to_budget_and_remainder_goes_last() {
    assert_eq!(split_fuel(10, &[1, 1, 1]).unwrap(), vec![3, 3, 4]);
    for (b, w) in [(5_000_000_000_000u64, vec![145, 250, 170, 616, 443, 165, 619, 1311]),
                   (u64::MAX / 2, vec![u64::MAX / 4, 3, 1]),
                   (7, vec![u64::MAX, u64::MAX])] {                      // Σw itself overflows u64
        let c = split_fuel(b, &w).unwrap();
        assert_eq!(c.iter().map(|&x| x as u128).sum::<u128>(), b as u128);   // catches u64 overflow and lost remainder
    }
}
#[test] fn split_budget_below_n_gives_zero_caps() { assert_eq!(split_fuel(5, &[1; 8]).unwrap(), vec![0, 0, 0, 0, 0, 0, 0, 5]); } // catches: remainder spread over several caps
#[test] fn initial_signatures_match_single_path_halves() {
    let seed: [u8; 32] = core::array::from_fn(|j| j as u8);
    let (c, g) = initial_signatures(&seed, 3);
    assert_eq!(c, u64::from_be_bytes(seed[0..8].try_into().unwrap()) ^ 3);
    assert_eq!(g, u64::from_be_bytes(seed[8..16].try_into().unwrap()) ^ 3);  // catches: both halves the same (s_i cancels)
}
#[test] fn split_rejects_bad_weights() { assert!(split_fuel(10, &[]).is_err()); assert!(split_fuel(10, &[1, 0]).is_err()); }
#[test] fn resolve_clean_exit_needs_complete_record() {
    assert_eq!(resolve_sub_instance(ChildExit::Code(0), Some(rec(true)), 100, 7, E).unwrap(), rec(true));
    assert!(resolve_sub_instance(ChildExit::Code(0), Some(rec(false)), 100, 7, E).is_err());
    assert!(resolve_sub_instance(ChildExit::Code(0), None, 100, 7, E).is_err());
}
#[test] fn resolve_timeout_keeps_last_save_and_charges_cap_plus_one() {
    for code in [87, 83] {
        let r = resolve_sub_instance(ChildExit::Code(code), Some(rec(false)), 100, 7, E).unwrap();
        assert_eq!((r.solution.as_str(), r.fuel_consumed, r.runtime_signature), (rec(false).solution.as_str(), 101, rec(false).runtime_signature));
        let r = resolve_sub_instance(ChildExit::Code(code), None, 100, 7, E).unwrap();
        assert_eq!((r.solution.as_str(), r.fuel_consumed, r.runtime_signature), (E, 101, 7));
    }
}
#[test] fn resolve_signal_fails_nonce() { assert!(resolve_sub_instance(ChildExit::Signal, Some(rec(true)), 100, 7, E).is_err());
                                         assert!(resolve_sub_instance(ChildExit::Code(84), Some(rec(true)), 100, 7, E).is_err()); }
#[test] fn combine_matches_spec() {
    let seed = [7u8; 32];
    let a = SubInstanceRecord { solution: serde_json::to_string(&"x").unwrap(), fuel_consumed: 50,  runtime_signature: 0x11, complete: true };
    let b = SubInstanceRecord { solution: serde_json::to_string(&"y").unwrap(), fuel_consumed: 999, runtime_signature: 0x22, complete: true };
    let (sol, fuel, sig) = combine(&seed, &[100, 100], &[a, b]);
    assert_eq!(sol, serde_json::to_string(&vec!["x", "y"]).unwrap());     // catches: wrong join or quoting
    assert_eq!(fuel, 50 + 101);                                          // catches: missing min(fuel, cap + 1) clamp
    assert_eq!(sig, u64::from_be_bytes(seed[0..8].try_into().unwrap()) ^ 0x11 ^ 0x22); // catches: missing seed term, or + instead of ^
    let (_, f, _) = combine(&seed, &[u64::MAX, 1], &[rec_with_fuel(u64::MAX), rec_with_fuel(5)]);
    assert_eq!(f, u64::MAX);                                             // catches: overflow panic or wrap (saturating arithmetic required)
}
#[test] fn record_roundtrip_and_corrupt_detection() {
    // write_record_atomic then read_record returns an equal record; a file truncated to half its bytes -> Err;
    // a missing path -> Ok(None); after a write, no "*.tmp" sibling remains in the directory.
}
#[test] fn child_args_carry_gpu_and_flags() {
    let a = child_args(&spec_with(/*gpu*/ 3, /*sub_index*/ 5, /*cap*/ 77, /*hyper*/ None));
    // assert the exact subsequences ["--gpu","3"], ["--sub-instance","5"], ["--sub-fuel","77"], ["--sub-output",<record_path>], ["--ptx",<ptx>]
    // are present; and that "--hyperparameters" is absent when hyper is None
}
#[test] fn child_args_preserve_hyperparameters() {
    let h = r#"{"a b":"q\"u ö"}"#;
    let a = child_args(&spec_with(0, 0, 1, Some(h)));
    let i = a.iter().position(|x| x == "--hyperparameters").unwrap();
    assert_eq!(a[i + 1], OsString::from(h));                             // catches: shell-joining or escaping
}
```

  Test-local helpers: `const E: &str = "\"<serde_json of an empty test solution>\"";` and
  `fn rec(complete: bool) -> SubInstanceRecord`, a fixed record with `solution = "\"s\""`,
  `fuel_consumed = 42`, `runtime_signature = 0xABCD` and the given `complete`.
- [ ] **Step 2: Run** `cargo test -p tig-runtime` locally (no features, no GPU needed). Expected: compile failure.
- [ ] **Step 3: Implement** to the signatures. `combine` builds `"[" + solutions.join(",") + "]"`.
  All fuel arithmetic uses `saturating_add` (`cap + 1`, and the sum). `rec_with_fuel(f)` and
  `spec_with(..)` are test-local helpers.
- [ ] **Step 4: Run** the Step 2 command. Expected: all pass.
- [ ] **Step 5: Mutation check.** Make each change, confirm the named test fails, restore:
  - compute `split_fuel` in `u64` → the overflow case;
  - sum the weights in `u64` (keep the products in `u128`) → the `[u64::MAX, u64::MAX]` case;
  - drop the remainder → the `[3, 3, 4]` case;
  - treat 83 as a nonce failure → the timeout test;
  - accept an incomplete record on exit 0 → the clean-exit test;
  - drop `--gpu` from `child_args` → `child_args_carry_gpu_and_flags`;
  - spread the remainder one unit per cap from the front → `split_budget_below_n_gives_zero_caps`;
  - use `seed[8..16]` for both CPU and GPU → `initial_signatures_match_single_path_halves`.
- [ ] **Step 6: Commit** `tig-runtime/src/sub_instances.rs` and `tig-runtime/src/main.rs`.

### Task 4: Verifier `sub_instances` arm

**Files:** Modify `tig-verifier/src/main.rs` (a new `"c009"` match arm only) and `tig-verifier/Cargo.toml`
(`c009 = ["cuda", "tig-challenges/c009"]`, `cur_decomposition = ["c009"]`).

**Interfaces:** Consumes `c009::{Challenge::generate_sub_instances, Challenge::evaluate_solution, aggregate_quality, NUM_SUB_INSTANCES, Solution}`.
Output contract, unchanged from the other challenges: last stdout line `quality: <i32>`, or a
non-zero exit with the error.

- [ ] **Step 1:** Implement per §5.5. Parse `Vec<c009::Solution>`; a length other than 8 is
  `Invalid solution`; a parse failure is `Invalid solution. Cannot convert to Vec<c009::Solution>`.
- [ ] **Step 2: Test on tig-gpu** with hand-written output files, run through `tig-verifier` built by
  `DEV "cargo build -r -p tig-verifier --features c009"`. Settings use track `m=2000,n=2000,poly=true`.
  - 8 × `0..k` solutions (k taken from `sub_instance_fuel_weights`, printed by a scratch
    `cargo run --example`, which is not committed) → `quality:` in `1..=1000000`.
  - 7 solutions → non-zero exit.
  - 8 empty solutions → `quality: 0`.
  - one malformed solution → non-zero exit.
- [ ] **Step 3: Commit** the two files.

### Task 5: Runtime `sub_instances` arm (parent and child)

**Files:** Modify `tig-runtime/src/main.rs` and `tig-runtime/Cargo.toml`:
`c009 = ["cuda", "tig-challenges/c009"]`, `cur_decomposition = ["c009"]`, and a new dependency
`libc = "0.2"` for `prctl`. It is not a dependency today; `Cargo.lock` already has `libc 0.2.172`.

**Interfaces:**
- Consumes: Task 3 (everything) and Task 1 (`sub_instance_fuel_weights`, `generate_sub_instances`).
- Produces the hidden clap args (`.hide(true)`): `--sub-instance <usize>`, `--sub-fuel <u64>` and
  `--sub-output <PathBuf>`. All three are required together.

- [ ] **Step 1: Parent** (no `--sub-instance`, challenge c009):
  - Parse the track and compute `w`, `caps`, and `gpu = --gpu.unwrap_or(nonce % device_count)`.
  - Create a temp dir `tig-runtime-<nonce>-<pid>` under `std::env::temp_dir()`.
  - For each `i`, run `Command::new(std::env::current_exe()?).args(child_args(..))` with stdout and
    stderr inherited, wait for it, map `ExitStatus` to `ChildExit`, then `read_record` and
    `resolve_sub_instance`.
  - On `Err`, delete the temp dir, return the error (main exits 84), and write no `<nonce>.json`.
  - Otherwise `combine`, write `OutputData` exactly as the single path does (same field order, same
    `jsonify`), delete the temp dir, and return `Ok`.
  - Children get `PR_SET_PDEATHSIG(SIGKILL)` through `pre_exec` (`libc`), so killing the parent kills the child.
    Capture `std::process::id()` before spawning; in `pre_exec`, after `prctl`, call `libc::_exit(1)`
    if `libc::getppid()` differs from it. That covers a parent that died before `prctl` ran.
- [ ] **Step 2: Child** (`--sub-instance i`):
  - Compute `(c_i, g_i) = initial_signatures(seed, i)`. Set `__fuel_remaining = cap` and
    `__runtime_signature = c_i`.
  - Replace the PTX immediate with `cap.checked_mul(20)`. On `None` return an error, which exits 84;
    never wrap. Then load the module.
  - Generate `generate_sub_instances(&seed, &track, &[i], …)` on `ctx.default_stream()`, synchronise,
    and zero `__cudarc_fuel_used`. Copy the `extern "C" { static __cudarc_fuel_used: AtomicU64; }`
    block from cur-testbed `tig-runtime/src/main.rs:415-424`.
  - Launch `initialize_kernel(g_i)` on `ctx.fuel_check_stream()`.
  - The parent passes `c_i ^ g_i` as `initial_signature` to `resolve_sub_instance`.
  - `save_solution`: synchronise, run `finalize_kernel` as the single GPU path does, and compute
    `consumed = gpu/20 + cpu`. If `consumed <= cap`, call `write_record_atomic(.., complete: false)`;
    otherwise drop the save.
  - After `entry_point` returns (any result), finalize once more and write the record with
    `complete: true`, `fuel_consumed = consumed.min(cap + 1)` and the last accepted solution
    (`serde_json` of `Solution::new()` if none). Return `Ok`.
- [ ] **Step 3: Smoke test on tig-gpu.** Run `simple_rand` on track `m=2000,n=2000,poly=true`,
  nonce 0, `--fuel 100000000000`. Expected: exit 0, and `0.json` with an 8-element solution array.
  `tig-verifier` (Task 4) prints a `quality:` line in `1..=1000000`.
- [ ] **Step 4: Commit** the two files.

### Task 6: Acceptance tests on tig-gpu

**Files:** Create `tig-runtime/tests/sub_instances_acceptance.py`. It is Python 3, uses only the
standard library, runs inside the container, and takes the paths of `tig-runtime`, `tig-verifier`
and the `lib/` folder as arguments.

Each case prints `PASS <name>` or `FAIL <name>: <detail>`, and the script exits non-zero on any
failure. Settings: `{"algorithm_id":"","challenge_id":"c009","track_id":"m=2000,n=2000,poly=true","block_id":"","player_id":""}`,
`rand_hash = "accept"`. "k-list" means the per-sub-instance `len(c_idxs)` from a `save_only` run.
"Pick sub-instance j with a unique k": take the lowest j whose k appears once in the k-list. If
nonce 0 has none, use the lowest nonce in 1–9 that does, and use that nonce for every case.

| Case | Assertions | Catches |
|---|---|---|
| `cpu_timeout_isolated` (§6 test 3) | pick sub-instance j with a unique k. `cpu_burn` on k_j: exit 0; sub-instance j = `0..k_j`; all others = `0..k`; verifier OK | timeout killing the run, or affecting other sub-instances |
| `cpu_timeout_deterministic` | two runs of the case above give byte-identical `0.json` | nondeterministic timeout handling |
| `timeout_no_save_scores_zero` (§6 test 4) | `cpu_burn_nosave` on k_j: sub-instance j is the empty solution and the verifier exit is 0 | empty solution invalidating the nonce |
| `gpu_overlimit_save_rejected` (§6 test 5) | `gpu_burn_then_save` on k_j, with `--fuel` such that cap_j is reached within 60 s (calibrate once and record the value in the script): sub-instance j holds solution A (`0..k`), not B | missing cap check in `save_solution` |
| `generation_not_charged` (§6 test 6) | with `save_only`, every sub-instance's fuel is below a threshold T. Set T between the measured values with and without the `__cudarc_fuel_used` reset, and record both | missing reset |
| `fuel_below_n` (Review Focus 1) | `--fuel 5`: exit 0 and 8 empty solutions | zero caps crashing |
| `abort_fails_nonce` (Review Focus 2) | `abort` on k_j: runtime exit 84 and no `0.json` | signal mapped to timeout instead of nonce failure |
| `parent_killed_kills_child` (Review Focus 2) | start `cpu_burn` on k_j with `--fuel 10000000000000`, so the child runs for a long time. After 5 s, `os.kill(parent_pid, SIGKILL)` using the PID captured from `Popen`. Within 2 s, no `/proc/*/cmdline` contains both `tig-runtime` and `--sub-instance`. Scan `/proc` in Python; `pgrep` is not in the image. | missing `PR_SET_PDEATHSIG` (orphaned children keep burning the GPU) |
| `concurrent_nonces_same_output` (Review Focus 3) | nonces 0 and 1 started together with the same `--output`: both are correct and the folder holds only `0.json` and `1.json` | temp-name collisions, leftovers |
| `sketchy_end_to_end` | `sketchy`, nonce 0, default hyperparameters, `--fuel 1000000000000`: exit 0, verifier `quality:` > the `simple_rand` quality for the same nonce | broken real-algorithm path |

Scope note: `gpu_overlimit_save_rejected` uses an instrumented algorithm kernel, because only an
instrumented kernel raises the out-of-fuel error (spec §3). It does not cover solvers that only call
cuBLAS and cuSOLVER; those never see the error, and their saves are limited only by the
`consumed <= cap` check. That gap is by owner decision and is measured in Task 8, not tested here.

- [ ] **Step 1:** Write the script with all the cases.
- [ ] **Step 2:** Sync, build the release runtime and verifier with `--features c009` and rebuild the
  three algorithms. Run the script in the background, logging to `/data/accept.log`. Expected: every
  line `PASS`, exit 0.
- [ ] **Step 3: Mutation check** (one rebuild each, restore after):
  - remove the cap check in the child's `save_solution` → `gpu_overlimit_save_rejected` fails;
  - remove the `__cudarc_fuel_used` reset → `generation_not_charged` fails;
  - fail the nonce on exit 87 → `cpu_timeout_isolated` fails;
  - remove the `pre_exec` `PR_SET_PDEATHSIG` → `parent_killed_kills_child` fails.
- [ ] **Step 4: Commit** the script, recording the calibrated `--fuel` and T values in comments.

### Task 7: c001–c008 byte-identical regression (§6 test 1)

**Files:** Create `tig-runtime/tests/regression_single_path.py`.

- [ ] **Step 1: Write the script.** For each challenge in the table below:
  - Use image `ghcr.io/tig-foundation/tig-monorepo/<name>/dev:0.0.8`. First run
    `docker manifest inspect` on all eight and stop if any is missing. On 2026-12-02, the images for
    hypergraph, satisfiability, vector_search and energy_arbitrage were confirmed; the other four were
    not checked.
  - Extract the first `upstream/main:tig-algorithms/lib/<name>/*.tar.gz`, alphabetically (it contains
    `amd64/<alg>.so`, plus `ptx/<alg>.ptx` for GPU challenges).
  - Build **old** binaries from a `blank_slate` @ `8732c632` checkout at `/data/tig-monorepo-base`, and
    **new** binaries from `/data/tig-monorepo`, each with
    `cargo build -r -p tig-runtime -p tig-verifier --features <name>` inside that image.
  - Run nonces 0, 1 and 2 with default `--fuel`.
  - Compare the `<nonce>.json` bytes, the runtime exit codes, and the verifier stdout and exit code.

| id | name | track |
|---|---|---|
| c001 | satisfiability | `n_vars=5000,ratio=4267` |
| c002 | vehicle_routing | `n_nodes=600` |
| c003 | knapsack | `n_items=1000,budget=5` |
| c004 | vector_search | `n_queries=7000` |
| c005 | hypergraph | `n_h_edges=10000` |
| c006 | neuralnet_optimizer | `n_hidden=4` |
| c007 | job_scheduling | `n=50,s=flow_shop` |
| c008 | energy_arbitrage | `s=baseline` |

  The tracks are the first `active_tracks` in tig-backend `config/prod.json`.
- [ ] **Step 2: Run** in the background on tig-gpu, logging to `/data/regression.log`. Expected:
  `IDENTICAL` for all 24 (challenge, nonce) pairs. A run that fails identically under both binaries
  (same exit code and stderr) still counts as identical. Report such runs as notes, not as passes of
  the algorithm.
  After each `cargo build`, copy `target/release/tig-runtime` and `tig-verifier` to
  `/data/regress-bin/<old|new>/<name>/` and run from there. Every feature build writes to the same
  `target/release/` path, so running from `target/` risks comparing the wrong binaries.
- [ ] **Step 3: Mutation check, two mutations, one at a time.**
  - In the new build, change the single GPU path's `gpu_fuel_scale` to 21 → the c004–c006 rows must
    show `DIFFERENT`.
  - In the new build, change `u64::from_be_bytes(seed[0..8]…)` for the CPU `__runtime_signature`
    initialisation (`main.rs`, single path) to `from_le_bytes` → **all** 24 rows must show
    `DIFFERENT`. Without this, the CPU rows' comparison is never shown to discriminate.

  Restore both.
- [ ] **Step 4: Commit** the script.

### Task 8: Measurements, calibration proposal, report

**Files:** Create `docs/ai/reports/2026-12-cur-calibration.html`. It is self-contained, with figures
as base64 PNGs. Raw JSONL goes in `docs/ai/reports/data/2026-12-cur-calibration/`, only if under 1 MB.

- [ ] **Step 1: Per-child overhead.** For each design track that fits the T4, measure parent wall time
  minus the sum of the children's in-library solve time over 5 nonces with `sketchy`. Do it by
  temporarily adding `eprintln!` timing lines to the child, on an uncommitted local patch.
- [ ] **Step 2: Fuel per sub-instance.** Run `sketchy` and `simple_rand` with a budget large enough
  that nothing times out, ≥5 seeds per track, and record `(m, n, poly, true_rank, target_k, fuel_i)`.
  Fit candidate weights (`k`, `k²`, `k·(m+n)`, `k²·(m+n)`) and report the correlation with fuel.
- [ ] **Step 2b: Unmetered work** (spec §7). For the same runs, record per sub-instance:
  - CPU fuel (`cap - __fuel_remaining`) and GPU fuel (`gbl_FUELUSAGE / 20`), from an uncommitted
    `eprintln!` patch in the child's final record write;
  - GPU time in metered calls (instrumented algorithm kernels, `cublasSgemm_v2`) versus unmetered
    ones (cuSOLVER, other cuBLAS, challenge kernels and helpers such as `evaluate_fast_fnorm`).
    Use `nsys profile --trace=cuda,cublas,cusolver` if `nsys` is in the image (check with
    `DEV "which nsys"`). Otherwise use an uncommitted patch to `sketchy` and `simple_rand` that
    brackets their library calls with CUDA events.
  Report the unmetered share per algorithm and track.
- [ ] **Step 3: Write the report.** Include a claim table (§ "Measured vs estimated" in the owner's
  CLAUDE.md), the overhead table, the unmetered-share table from Step 2b, fuel-vs-k plots, the proposed weight formula, a proposed
  `max_fuel_budget`, and the `challenges.c009` JSON entry for backend `test.json` (§5.9). Open the
  file and check every figure renders before committing.
- [ ] **Step 4: Commit** the report. **Stop.** Changing `w_i = target_k_i` to the proposed formula
  needs the owner's approval, after which it is a one-line change in `sub_instance_fuel_weights` plus
  updating `weights_are_target_ks_and_positive`.
