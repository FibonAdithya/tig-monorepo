# CUR decomposition as a standard challenge, with per-sub-instance fuel caps

Status: approved by owner, 2026-12-02; revised the same day after review (signature start values, solver seed via `rng.gen()`, command-line exposure stated, library fuel facts). Challenge ID c009. Branch `cur-challenge` (local, from `upstream/blank_slate` @ `8732c632`).
Source of the CUR work being ported: `upstream/cur-testbed` @ `79e6f067` (worktree
`~/TIG/tig-worktrees/cur-testbed`).

## 1. Intent

CUR decomposition (c009) currently lives on `cur-testbed` as a research branch. Each nonce is eight
independent CUR problems. The runtime and verifier each have a special branch for c009, the fuel budget
is split evenly across the eight problems, and the module, docs and experiments are spread around the
repo in places no other challenge uses.

We want two things:

1. **A general "instance = list of sub-instances" mechanism in the runtime and verifier.** Each
   sub-instance runs against its own fuel cap. A sub-instance that runs out of fuel times out and
   scores from its last saved solution, and the other sub-instances still run. Existing challenges
   are the one-sub-instance case and behave exactly as today.
2. **CUR in the standard challenge layout**, on a clean branch from `blank_slate`. Only the
   challenge, its README and its algorithms come across. The research stays on `cur-testbed`.

## 2. Goals, non-goals, anti-goals

Goals
- Per-sub-instance fuel caps, derived from the benchmark's single `fuel_budget`.
- Running out of fuel in one sub-instance, on either CPU or GPU, does not affect the others.
- CUR's files follow the same layout as the other challenges (section 5.7).
- Protocol, `tig-structs` and `tig-backend` code are unchanged. The backend only needs a config entry.

Non-goals
- Passing solutions from one sub-instance to the next. This was considered and dropped: the
  sub-instances are different matrices, so indices from one mean nothing in another.
- Changing the LLVM fuel pass, cudarc, or the protocol's fuel fields.
- Porting the research material: `experiments/`, `docs/cur.tex`, the example binaries, the C3 job
  configs and the audited results.
- Wiring in ECHO (bit-identical cross-GPU cudarc, `~/TIG/echo_ops`). This is deferred to a follow-up
  project, after this one, by owner decision on 2026-12-02. ECHO removes cuSOLVER and supports only
  `gemm`/`gemm_ex` in cuBLAS, while CUR uses `geqrf`, `orgqr`, `trsm`, `nrm2`, `axpy` and `copy`, and
  `sketchy` also uses `gesvd` and `geam`. ECHO would also have to be scoped to c009 builds only, so
  c001–c008 stay byte-identical. The follow-up starts by measuring CUR's cross-GPU reproducibility
  (T4 against the testbed's L40 report).
- Final calibration of CUR's fuel weights and track constants. This design delivers a placeholder
  weight and the measurement to replace it (section 7).
- Metering cuSOLVER, or charging cuBLAS calls other than `Sgemm` by size. Both are left as they are
  (owner decision, 2026-12-02). Fuel therefore does not limit that work (section 3). Section 7 measures
  how much of CUR's GPU time falls outside the meter, so the gap is known when it is revisited.

Anti-goals (failure even if it works)
- **Any change to the output of an existing challenge.** c001–c008 must produce byte-identical
  `OutputData` (solution, `fuel_consumed`, `runtime_signature`) and identical verifier quality. Any
  drift makes re-runs of existing benchmarks fail to reproduce, which triggers reports.
- **A timed-out sub-instance's result depending on anything other than the seed and the algorithm.**
  Re-running the nonce must reproduce the same output.
- Anything that requires external tools (slave, `method_verification.py`, the proof verifier,
  tig-reporting, tig-arbitration, Talos, the community pool) to change how they call `tig-runtime`.

## 3. Constraints (verified facts)

| Fact | Source |
|---|---|
| CPU fuel exhaustion calls `exit(87)` after printing the CPU runtime signature to stdout | tig-foundation/llvm `llvm/lib/Transforms/FuelRTSig/FuelRTSig.cpp:699-729` (branch `v19.1.7-memory-check`) |
| Memory-limit overrun calls `exit(83)` and prints nothing | same file, `:806-827` |
| GPU fuel exhaustion does not exit. On a `fuel_check_stream`, every launch runs `finalize_kernel` afterwards and returns `Err(TIG_ERROR_OUT_OF_FUEL)` when `gbl_ERRORSTAT != 0` | tig-foundation/cudarc @ `b3fccf5` `src/driver/safe/launch.rs:321-351` |
| The GPU fuel limit is a PTX immediate (`0xdeadbeefdeadbeef`), replaced by `cap × 20` at module load | `tig-binary/scripts/build_ptx:226`, `tig-runtime/src/main.rs` (GPU arm) |
| `initialize_kernel(signature)` resets `gbl_FUELUSAGE`, `gbl_ERRORSTAT` and `gbl_SIGNATURE` | `tig-binary/src/framework.cu` |
| `entry_point` already wraps `solve_challenge` in `catch_unwind` | `tig-binary/src/entry_point_template.rs` |
| `tig-protocol` does not depend on `tig-challenges`. `tig-backend` Rust code has no `tig_challenges` use (GitHub code search) | `tig-protocol/Cargo.toml`, `gh api search/code` |
| `fuel_consumed` goes into the Merkle leaf (`OutputMetaData`). Nothing in the monorepo compares it with the budget | `grep -rn fuel_consumed tig-protocol tig-structs tig-benchmarker tig-verifier` |
| `method_verification.py` treats any non-zero runtime exit as a failure | `tig-benchmarker/method_verification.py:97` |
| The backend's challenge config lives in `tig-backend/config/{prod,test}.json` under `challenges.cNNN` (`ChallengeConfig`) | tig-backend `config/prod.json` |
| Building and running `.so` algorithms needs the `ghcr.io/tig-foundation/tig-monorepo/<challenge>/dev` image (custom LLVM at `/opt/llvm`) | `Dockerfile.dev:37-47` |
| Test box: `tig-gpu` = EC2 `g4dn.2xlarge`, Tesla T4 16 GB (sm_75), driver 620.70.06 (CUDA 13.5), docker with the NVIDIA runtime, data-root on the `/data` instance store (wiped on instance stop). The laptop has docker but no GPU. `cur-testbed`'s numbers come from L40 runs through C3 (`.c3`), so T4 timings will not match them | `ssh tig-gpu 'nvidia-smi; docker info'` on 2026-12-02 |
| Every CUR sub-instance carries the nonce generation seed (`seed: *seed`), and `sample_design_metadata` is `pub` and returns the planted `singular_indices`, `right_pairing` and `singular_values`. With the public generator, an algorithm can rebuild the exact SVD of A | cur-testbed `tig-challenges/src/cur_decomposition/mod.rs:150-161, 267, 821` |
| GPU library fuel: `cublasSgemm_v2` charges `m·n·k` (×5). The other 723 cuBLAS entry points charge a flat 5 per call. cuSOLVER (`geqrf`, `orgqr`, `gesvd`, …) charges nothing | cudarc `b3fccf5`: `grep -rhn "add_fuel_used(" src \| sort \| uniq -c`; `grep -rn fuel src/cusolver` → 0 hits |
| The GPU out-of-fuel error is raised only when an instrumented kernel exits. Library calls alone never raise it. Challenge `.cu` kernels are not instrumented (`kernels_to_ignore`), so challenge kernels and helpers cost no GPU fuel | `tig-binary/scripts/build_ptx:222-230, 279-281` |
| CPU and GPU runtime signatures are both `initial value XOR block hashes`, so equal initial values cancel when the two are XORed | LLVM `FuelRTSig.cpp:783, 1004`; `build_ptx` `atom.global.xor` |
| `runtime_signature` is written into the Merkle leaf (`OutputMetaData`), but nothing re-runs a nonce and compares it. `method_verification.py` compares only quality. No hits in local copies of tig-backend (2026-10-26), tig-arbitration (2026-10-26) or tig-reporting (2026-07-08) | `tig-protocol/src/contracts/benchmarks.rs:364-368`; `method_verification.py` |
| The other challenges stopped passing the nonce seed to solvers in `2703c9af` ("Obfuscate seeds"): they set `seed: rng.gen()` from the generator's RNG. Every challenge still passes settings, `rand_hash` and nonce to `tig-runtime` on the command line, and `calc_seed` is public, so a solver can always recompute the nonce seed. Code review is the defence against that | `git show 2703c9af`; `tig-runtime/src/main.rs` |
| **CUR is c009 (owner decision, 2026-12-02).** The ID is also defined on the older upstream branches `c009_influence_maximisation` and `c009_zk_optimization`, and `c008_cur_decomposition` exists. Those branches do not change this decision | `git show upstream/<branch>:tig-challenges/Cargo.toml` |

## 4. Approaches considered

**Where caps come from**
1. Even split of `fuel_budget` (today's c009 behaviour). Rejected: CUR sub-instance cost varies
   roughly 30× across one nonce (k=145 took 0.38 s, k=1311 took 12.6 s on L40 8000² per
   `experiments/cur_testbed/results/l40_8000x8000_poly_seed0_verifier_fast_u/README.md`; branch-reported,
   not re-measured).
2. **Chosen: the challenge supplies a weight per sub-instance, and the runtime splits `fuel_budget` by
   those weights.** No protocol or backend change.
3. Per-sub-instance caps in protocol config. Rejected: CUR's k is random per nonce, so fixed caps can't
   follow it, and it changes `tig-structs`, the backend and its pinned monorepo rev.

**How CUR fits the layout**
- **Chosen: generic sub-instances.** A challenge can declare a list of sub-instances, and the runtime
  and verifier handle the list.
- Rejected: CUR as one bundled instance with 8 matrices and one cap. It fits today's layout with no
  runtime change, but loses per-sub-instance caps and timeouts.

**How the other sub-instances survive a CPU timeout (`exit(87)`) or memory overrun (`exit(83)`)**
- **A. Chosen: one child process per sub-instance, inside `tig-runtime`.** No change to algorithms,
  the LLVM pass, callers or existing binaries, and each sub-instance starts from a clean process. The
  cost is per-child setup (CUDA context, PTX load, instance generation), measured in section 7.
- B. Change the LLVM pass to panic instead of exiting, and catch the panic in-process. Rejected:
  toolchain change and algorithm rebuilds, and leftover threads, leaked memory and in-flight CUDA work
  can change later sub-instances' signatures.
- C. Callers loop over sub-instances. Rejected: the merge logic would live in 8+ external tools, and
  any divergence produces false non-reproducibility reports.

## 5. Design

### 5.1 Challenge contract

**Existing challenges are not edited.** They keep the current `dispatch_challenge!(cNNN, cpu|gpu)`
path, which is the one-sub-instance case. Not touching their code is how the byte-identical
requirement is met. *(Builder's-call alternative, not chosen: give every module N=1 defaults through
a macro. It is more uniform, but means touching 8 modules for no behaviour change.)*

A challenge opts into sub-instances by providing, in addition to `Track`, `Challenge` and `Solution`:

```rust
impl Challenge {
    /// CPU-only and cheap: no GPU context needed. len() == number of sub-instances (N >= 1).
    /// Every weight must be >= 1.
    pub fn sub_instance_fuel_weights(seed: &[u8; 32], track: &Track) -> Result<Vec<u64>>;

    /// Generate the requested sub-instances. A child process asks for [i]; the verifier asks for
    /// 0..N. One code path, so sub-instance i is bit-identical either way.
    pub fn generate_sub_instances(seed: &[u8; 32], track: &Track, indices: &[usize],
                                  module, stream, prop) -> Result<Vec<Self>>;

    conditional_pub!(fn evaluate_solution(&self, solution: &Solution, module, stream, prop) -> Result<i32>);
}
conditional_pub!(fn aggregate_quality(sub_qualities: &[i32]) -> Result<i32>);
```

The exact signatures, CPU vs GPU variants and module placement are left to the builder. The fixed
parts are:
- the three roles (weights without the GPU, generation of a subset, per-sub-instance quality plus
  aggregation);
- the bit-identical requirement;
- weights ≥ 1.

**CUR's `Challenge.seed` must not be the generation seed** (my call; see the leak in section 3).
- Follow the other challenges (`2703c9af`): after `sample_design_metadata` has sampled all eight
  sub-instances, it draws eight more values `solver_seed_i = rng.gen::<[u8; 32]>()` from the same
  generator RNG, in index order, and stores them in the metadata. Sub-instance i gets
  `seed = solver_seed_i`. The draws come after all other sampling, so the planted matrices are
  unchanged from cur-testbed. Every caller samples metadata for all eight, so a child that generates
  only sub-instance i gets the same seed as the verifier.
- The solver seed is RNG output, so it cannot be turned back into the nonce seed, and the eight seeds
  differ, so the sub-instances' RNG streams differ.
- The sub-instance index is not in `Challenge`. It is still readable from the child's command line
  (`--sub-instance i`), and settings, `rand_hash` and nonce are on the command line in every challenge
  (section 3). An algorithm that reads its own arguments can recompute the nonce seed, rerun the
  generator, and learn the index and the planted SVD. This design does not try to close that route;
  moving only the index off the command line would not help while the seed stays recoverable.
  Code review is the defence, as for the other challenges.
- Test algorithms that need to target one sub-instance select it by `target_k`, passed as a
  hyperparameter.

`sample_design_metadata`, `DesignSubInstanceMetadata` and the generation internals become
`conditional_pub!` or private as defence in depth. The seed change stops solvers from receiving the
generation seed by accident; it does not stop a solver that sets out to recover it.

The runtime and verifier get a new dispatch arm, for example `dispatch_challenge!(c009, gpu, sub_instances)`.
The c009-specific branches on `cur-testbed` (`tig-runtime/src/main.rs:350-514`, `tig-verifier` c009
arm) are not ported. They are replaced by this generic arm.

### 5.2 Fuel caps

- `w = sub_instance_fuel_weights(seed, track)`, `N = w.len()`.
- `cap_i = floor(fuel_budget × w_i / Σw)` computed in `u128`, with the remainder
  `fuel_budget − Σ cap_i` added to `cap_{N-1}`, so the caps sum exactly to `fuel_budget`.
- `cap_i = 0` is allowed, and that sub-instance times out immediately.
- An empty weight list, or a weight of 0, is a runtime error (exit 84).
- **CUR placeholder weight:** `w_i = target_k_i`, taken from `sample_design_metadata`, which is
  CPU-only. Replaced after calibration (section 7).

### 5.3 Runtime: parent process (N > 1)

1. Parse settings and compute the seed as today. Compute `w` and the caps. No GPU context is needed.
2. For `i in 0..N`, sequentially: spawn `std::env::current_exe()` with the same positional args,
   `--ptx`, `--gpu` and `--hyperparameters`, plus the hidden flags `--sub-instance i`,
   `--sub-fuel cap_i` and `--sub-output <tmp path>`. Wait for it to exit.
3. Turn each child's outcome into a record `(solution, fuel_i, sig_i)`:

| Child exit | Record |
|---|---|
| 0 | the child's final record: last accepted solution, or empty `Solution::new()` if none; consumed fuel; final signature |
| 87 (CPU fuel) or 83 (memory) | **timed out.** Solution and signature from the last accepted save record. With no save: empty solution and the initial sub-instance signature (below). Fuel = `cap_i + 1` |
| anything else (runtime error 84, signal, missing or corrupt output) | whole nonce fails: parent exits 84 and writes no output file, matching today's single-path failure behaviour |

4. Combine:
   - `runtime_signature = u64(seed[0..8]) ^ XOR_i sig_i`. This is the scheme the testbed c009 branch
     already uses.
   - `fuel_consumed = Σ_i min(fuel_i, cap_i + 1)`. This can exceed `fuel_budget` by at most N, and
     nothing checks it (section 3).
   - `solution = serde_json::to_string(&Vec<Solution>)`, length N.

   Write the usual `<nonce>.json` (`OutputData`) and exit 0, even if some sub-instances timed out.
5. Kill or reap children if the parent is terminated. `PR_SET_PDEATHSIG` or a process group are both
   acceptable (builder's call). Today a killed `docker exec` client does not kill the in-container
   runtime either, so this is hygiene, not a regression fix.

### 5.4 Runtime: child process (`--sub-instance i`)

1. Load the library. Set `__fuel_remaining = cap_i` and `__runtime_signature = c_i`, where
   `c_i = u64(seed[0..8]) ^ i` and `g_i = u64(seed[8..16]) ^ i` (big-endian, as in the single path).
   CPU and GPU start from different values, as in the single path, so they do not cancel when XORed
   (section 3). `s_i = c_i ^ g_i` is the "initial sub-instance signature" used in 5.3: the value a
   record would carry if no instrumented code had run.
2. GPU: replace the PTX immediate with `cap_i × 20`. Load the module, generate
   `generate_sub_instances(seed, track, &[i])` on the **unmetered default stream**, synchronise, then
   reset `__cudarc_fuel_used` to 0. Copy the existing reset from `cur-testbed`
   `tig-runtime/src/main.rs:401-424`; generation is not charged to the innovator. Then launch
   `initialize_kernel(g_i)` on the `fuel_check_stream`.
3. `save_solution`: synchronise, run `finalize_kernel` and compute consumed fuel the way the existing
   GPU single path does.
   - **Accept** the save only if `consumed ≤ cap_i`. Then write the record (solution, consumed, signature)
     to `--sub-output` atomically (write to a temp file, then rename), so an `exit(87)` from another
     thread mid-write can't corrupt it.
   - **Reject** otherwise, keeping the previous record. Rejection covers results computed with
     kernels that ran past the GPU limit.
4. After `entry_point` returns, whether Ok, Err or a caught panic: write a final record marked
   complete, with the final fuel and signature, and exit 0.

### 5.5 Verifier (sub-instances arm)

1. Generate all N with `generate_sub_instances(seed, track, &(0..N))`.
2. Parse the solution as `Vec<Solution>`. A length other than N is an invalid solution.
3. Compute `q_i = evaluate_solution` for each sub-instance, then
   `quality = aggregate_quality(&q)`.
4. **For CUR, an empty solution scores 0 for that sub-instance instead of being rejected.**
   Malformed non-empty solutions (wrong count, out of range, duplicates) are still rejected.
5. CUR's `evaluate_solution` returns the sub-score scaled to `QUALITY_PRECISION` as `i32`, and
   `aggregate_quality` returns the rounded mean.

### 5.6 What is unchanged

- The CLI of `tig-runtime` and `tig-verifier`, apart from the hidden flags.
- The output file name and format, and exit codes as callers see them.
- The c001–c008 code paths.
- The slave, `method_verification.py`, `scripts/test_algorithm` (except the name→ID map entry),
  `tig-protocol`, `tig-structs`, `tig-backend` code, the LLVM pass and cudarc.

### 5.7 CUR file layout on `cur-challenge`

| Port to | From `cur-testbed` | Notes |
|---|---|---|
| `tig-challenges/src/cur_decomposition/mod.rs` | `mod.rs` | Generation and evaluation only. **Delete** `TRACKS`, `generate_single_instance`, `generate_independent_instances`, `IndependentGenerationTimings` and other timing structs, and `Instant` use |
| `tig-challenges/src/cur_decomposition/constants.rs` | `DESIGN_*`, strata, `L` | follows `energy_arbitrage/constants.rs` |
| inside `tig-challenges/src/cur_decomposition/` | `tig-challenges/src/cur_decomposition_scoring.rs` | no crate-root file |
| `tig-challenges/src/cur_decomposition/kernels.cu` | same | |
| `tig-challenges/src/cur_decomposition/README.md` | `OVERVIEW.md` and `docs/cur.tex` | written as the challenge description |
| `tig-algorithms/src/cur_decomposition/{mod.rs, template.rs, template.cu, template.md}` | same | `mod.rs` lists only the ported algorithms |
| `tig-algorithms/src/cur_decomposition/simple_rand/` | same | the simple working algorithm the grant guide asks for |
| `tig-algorithms/src/cur_decomposition/sketchy/` | same | strong baseline |
| `tig-algorithms/advances/cur_decomposition/.gitkeep` | none | every challenge has one |

Also:
- `optimal_fnorm()` becomes `conditional_pub!`, so algorithms can't read the verifier's target.
  `fast_linking_matrix` and `evaluate_fast_fnorm` stay public, since innovators use them.
- Not ported: the two root markdown files, `.c3`, `docs/cur.tex`, `experiments/*`, all CUR examples
  in `tig-algorithms/examples/` and `tig-challenges/examples/`, `tig-algorithms/lib/cur_decomposition/ptx/*`,
  and the algorithms `good_cur_alg`, `leverage`, `fast_algo` and `fastest_algo`.

### 5.8 Registration (follow `bc84cd98` on `cur-testbed`)

- `tig-challenges`: `lib.rs`, plus feature `c009 = ["cudarc", "cudarc/cublas", "cudarc/cusolver"]` and the `cur_decomposition` alias.
- `tig-algorithms`: `lib.rs` and `Cargo.toml`.
- `tig-binary`: `Cargo.toml`, and a `build_algorithm` case that runs `build_so` and `build_ptx`.
- `tig-runtime` and `tig-verifier`: `Cargo.toml` and a match arm.
- `scripts/test_algorithm`: name→ID map.
- `.github/workflows/build_algorithm.yml`: the `cur_decomposition/*` and `test/cur_decomposition/*` triggers.
- `tig-benchmarker/slave.yml`: the container.

### 5.9 Backend (proposal only; the Foundation owns `tig-backend`)

A `challenges.c009` entry for `config/test.json`:
- `name: cur_decomposition`, `type: gpu`.
- `active_tracks` keyed in `Track` serde form. `Track` declares `n, m, poly`, so it serializes as
  `"n=3000,m=2000,poly=false"`; parsing accepts any key order, but use the serialized order in config
  so string comparisons match. These are the
  five tracks from the deleted `TRACKS` constant.

  > **Correction (2026-12-06):** the example above is wrong. `impl_kv_string_serde!` sorts keys
  > when it serializes, so `Track` serializes as `"m=2000,n=3000,poly=false"` (sorted keys), not
  > `"n=3000,m=2000,poly=false"`, whatever the declaration order. Use the sorted form in config.
  > The original text is kept above for the record.
- `num_nonces_per_bundle`, `min_active_quality` and `max_fuel_budget` come from the calibration in
  section 7.

## 6. Acceptance tests

Each test names the defect it would catch.

1. **Existing challenges unchanged.** For each of c001–c008: one prebuilt algorithm from
   `upstream/main:tig-algorithms/lib/<challenge>/` (no source port needed, because the runtime loads
   the `.so`/`.ptx` directly), ≥3 fixed nonces, run with the `blank_slate` runtime and verifier and with
   the new ones. `OutputData` JSON must be
   byte-identical and verifier quality equal. *Catches:* any accidental edit to the single path.
2. **Cap split.**
   - Σ cap = budget for random weights and budgets, including `max_fuel_budget = 5e12` and
     `u64::MAX / 2`. *Catches:* rounding or remainder loss, and overflow from computing in `u64`.
   - The remainder goes to the last sub-instance. *Catches:* remainder dropped or misplaced.
   - Weight 0 or an empty list is an error. *Catches:* divide-by-zero, and silently skipped sub-instances.
3. **CPU timeout isolation.** A test algorithm whose hyperparameter makes it save once, then burn CPU
   fuel, in sub-instance j only.
   - The parent exits 0 and sub-instance j's solution is its pre-burn save. *Catches:* timeout killing
     the run.
   - `fuel_j = cap_j + 1`. *Catches:* timed-out fuel recorded wrongly.
   - All other sub-instances are complete. *Catches:* timeout affecting later sub-instances.
   - Two runs give byte-identical output. *Catches:* nondeterministic timeout handling.
4. **No save before timeout.** Same as test 3, but no save: sub-instance j gets an empty solution, the
   verifier scores it 0, and the nonce stays valid. *Catches:* the empty-solution-invalidates-nonce bug.
5. **GPU over-limit save rejected.** A test algorithm that saves after a launch has returned
   `TIG_ERROR_OUT_OF_FUEL`: the recorded solution is the earlier one. *Catches:* missing check in
   `save_solution`.
6. **Generation not charged.** Fuel for a solver that saves immediately ≈ the fuel of that save alone,
   with no generation cuBLAS/cuSOLVER fuel. *Catches:* missing `__cudarc_fuel_used` reset.
7. **Child vs verifier generation identical.** `generate_sub_instances(&[i])` equals element i of
   `generate_sub_instances(&(0..N))`, bitwise, for every i, over ≥3 seeds and every track. *Catches:*
   RNG or stream-order dependence on which subset is generated.
8. **`hide_verification`.** `optimal_fnorm` is not callable from an algorithm build. *Catches:* the
   leak in section 5.7.
9. **Malformed CUR solutions still rejected** (wrong k, out of range, duplicates). *Catches:* the
   empty-solution rule becoming a blanket pass.
10. **Solver seed is not the generation seed.** For every sub-instance, `challenge.seed` ≠ the nonce
    seed, and all N seeds are distinct. *Catches:* the regeneration leak returning, and identical RNG
    streams across sub-instances.

After implementation, mutation-check each new test: break the code it guards, confirm the test fails,
then restore.

## 7. Measurements to run (results go in a report; label MEASURED vs ESTIMATE)

Run on tig-gpu (Tesla T4) inside the c009 dev image. Timings are T4-specific. Fuel counts are
instruction-based and are what the weight calibration uses:
- **Per-child overhead:** context, PTX load and generation per track, compared with solve time for
  `sketchy`. The estimate of 0.3–0.5 s per child is unverified.
- **Fuel per sub-instance:** for `sketchy` and `simple_rand`, across ≥5 seeds per track, against k, m
  and n. Then propose a weight formula to replace `w_i = target_k_i`, and a `max_fuel_budget`.
- **Unmetered work:** for the same runs, split each sub-instance's fuel into CPU and GPU, and its GPU
  time into metered calls (instrumented algorithm kernels, `Sgemm`) and calls that charge no
  size-dependent fuel (cuSOLVER, other cuBLAS, challenge helpers such as `evaluate_fast_fnorm`).
  This shows how far fuel caps actually limit CUR solvers while the libraries stay unmetered.
- **Bundle size and minimum quality:** a proposal for `num_nonces_per_bundle` and `min_active_quality`
  for each track, based on measured quality distributions.

## 8. Rollout

1. Build on `cur-challenge` (local only; nothing is pushed until it is verified working).
2. Acceptance tests 1–9 pass, and mutation checks are done.
3. Measurements in section 7. Replace the placeholder weight.
4. Rebuild dev and runtime images. c001–c008 pick up the new runtime with no behaviour change (test 1).
5. Testnet:
   - c009 entry in backend `test.json`;
   - the `slave.yml` container;
   - `tig-runtime-c009` and `tig-verifier-c009` for the proof-verifier service.

   Run benchmarks, then re-run sampled nonces with `method_verification.py` and confirm they
   reproduce.
6. Mainnet: c009 in `prod.json`, coordinated with the Foundation.

## 9. Left to the builder

- Module split inside `tig-challenges/src/cur_decomposition/`, beyond the files named in section 5.7.
- Exact Rust signatures and the dispatch-macro shape for the sub-instances arm.
- Record file format for `--sub-output`. The fields are fixed: solution, fuel, signature, complete flag.
- How children are reaped (5.3 step 5).
- Whether the child generates the basis plus only sub-instance i, or more. It must stay bit-identical (test 7).
- Rebasing onto `test/blank_slate`, which is 2 commits ahead of `blank_slate` with c006 and c007 fixes, if wanted.
