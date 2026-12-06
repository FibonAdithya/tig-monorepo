#[cfg(any(feature = "c009", test))]
mod sub_instances;

use anyhow::{anyhow, Result};
use clap::{arg, Arg, Command};
use libloading::Library;
use serde_json::{Map, Value};
use std::{fs, panic, path::PathBuf};
use tig_challenges::*;
use tig_structs::core::{BenchmarkSettings, CPUArchitecture, OutputData};
use tig_utils::{dejsonify, jsonify};
#[cfg(feature = "cuda")]
use {
    cudarc::{
        driver::{CudaContext, CudaModule, CudaStream, LaunchConfig, PushKernelArg},
        nvrtc::Ptx,
        runtime::{result::device::get_device_prop, sys::cudaDeviceProp},
    },
    std::sync::Arc,
};

fn cli() -> Command {
    Command::new("tig-runtime")
        .about("Executes an algorithm on a single challenge instance")
        .arg_required_else_help(true)
        .arg(
            arg!(<SETTINGS> "Settings json string or path to json file")
                .value_parser(clap::value_parser!(String)),
        )
        .arg(
            arg!(<RAND_HASH> "A string used in seed generation")
                .value_parser(clap::value_parser!(String)),
        )
        .arg(arg!(<NONCE> "Nonce value").value_parser(clap::value_parser!(u64)))
        .arg(
            arg!(<BINARY> "Path to a shared object (*.so) file")
                .value_parser(clap::value_parser!(PathBuf)),
        )
        .arg(
            arg!(--hyperparameters [HYPERPARAMETERS] "Hyperparameters json string or path to json file")
                .value_parser(clap::value_parser!(String)),
        )
        .arg(
            arg!(--ptx [PTX] "Path to a CUDA ptx file")
                .value_parser(clap::value_parser!(PathBuf)),
        )
        .arg(
            arg!(--fuel [FUEL] "Optional maximum fuel parameter")
                .default_value("2000000000")
                .value_parser(clap::value_parser!(u64)),
        )
        .arg(
            arg!(--output [OUTPUT_FOLDER] "If set, the output data will be saved to this folder (default current directory)")
                .value_parser(clap::value_parser!(PathBuf)),
        )
        .arg(
            arg!(--gpu [GPU] "Which GPU device to use")
                .value_parser(clap::value_parser!(usize)),
        )
        // Hidden: set only by the parent process when it runs one sub-instance in a child.
        .arg(
            Arg::new("sub-instance")
                .long("sub-instance")
                .value_name("SUB_INSTANCE")
                .value_parser(clap::value_parser!(usize))
                .hide(true)
                .requires("sub-fuel")
                .requires("sub-output"),
        )
        .arg(
            Arg::new("sub-fuel")
                .long("sub-fuel")
                .value_name("SUB_FUEL")
                .value_parser(clap::value_parser!(u64))
                .hide(true)
                .requires("sub-instance")
                .requires("sub-output"),
        )
        .arg(
            Arg::new("sub-output")
                .long("sub-output")
                .value_name("SUB_OUTPUT")
                .value_parser(clap::value_parser!(PathBuf))
                .hide(true)
                .requires("sub-instance")
                .requires("sub-fuel"),
        )
}

/// Hidden child-process arguments: run sub-instance `index` against its own fuel cap and write
/// its record to `output`.
pub struct SubInstanceArgs {
    pub index: usize,
    pub fuel: u64,
    pub output: PathBuf,
}

fn main() {
    let matches = cli().get_matches();

    if let Err(e) = compute_solution(
        matches.get_one::<String>("SETTINGS").unwrap().clone(),
        matches.get_one::<String>("RAND_HASH").unwrap().clone(),
        *matches.get_one::<u64>("NONCE").unwrap(),
        matches.get_one::<PathBuf>("BINARY").unwrap().clone(),
        matches.get_one("hyperparameters").cloned(),
        matches.get_one::<PathBuf>("ptx").cloned(),
        *matches.get_one::<u64>("fuel").unwrap(),
        matches.get_one::<PathBuf>("output").cloned(),
        matches.get_one::<usize>("gpu").cloned(),
        matches
            .get_one::<usize>("sub-instance")
            .map(|&index| SubInstanceArgs {
                index,
                fuel: *matches.get_one::<u64>("sub-fuel").unwrap(),
                output: matches.get_one::<PathBuf>("sub-output").unwrap().clone(),
            }),
    ) {
        eprintln!("Runtime Error: {}", e);
        std::process::exit(84);
    }
}

pub fn compute_solution(
    settings: String,
    rand_hash: String,
    nonce: u64,
    library_path: PathBuf,
    hyperparameters: Option<String>,
    ptx_path: Option<PathBuf>,
    max_fuel: u64,
    output_folder: Option<PathBuf>,
    gpu_device: Option<usize>,
    sub_instance: Option<SubInstanceArgs>,
) -> Result<()> {
    let settings = load_settings(&settings);
    if sub_instance.is_some() && settings.challenge_id != "c009" {
        return Err(anyhow!(
            "--sub-instance is only supported for c009, not {}",
            settings.challenge_id
        ));
    }
    let seed = settings.calc_seed(&rand_hash, nonce);

    let hyperparameters = hyperparameters.map(|x| load_hyperparameters(&x));

    let library = load_module(&library_path)?;
    let fuel_remaining_ptr = unsafe { *library.get::<*mut u64>(b"__fuel_remaining")? };
    unsafe { *fuel_remaining_ptr = max_fuel };
    let runtime_signature_ptr = unsafe { *library.get::<*mut u64>(b"__runtime_signature")? };
    unsafe { *runtime_signature_ptr = u64::from_be_bytes(seed[0..8].try_into().unwrap()) };

    let output_file = match output_folder {
        Some(folder) => {
            fs::create_dir_all(&folder)?;
            folder.join(format!("{}.json", nonce))
        }
        None => format!("{}.json", nonce).into(),
    };

    macro_rules! dispatch_challenge {
        ($c:ident, cpu) => {{
            let track_id = if settings.track_id.starts_with('"') && settings.track_id.ends_with('"')
            {
                settings.track_id.clone()
            } else {
                format!(r#""{}""#, settings.track_id)
            };
            let track = serde_json::from_str(&track_id).map_err(|_| {
                anyhow::anyhow!(
                    "Failed to parse track_id '{}' as {}::Track",
                    settings.track_id,
                    stringify!($c)
                )
            })?;

            // library function may exit 87 if it runs out of fuel
            let solve_challenge_fn = unsafe {
                library.get::<fn(
                    &$c::Challenge,
                    &dyn Fn(&$c::Solution) -> Result<()>,
                    Option<String>,
                ) -> Result<()>>(b"entry_point")?
            };

            let challenge = $c::Challenge::generate_instance(&seed, &track)?;

            let save_solution_fn = |solution: &$c::Solution| -> Result<()> {
                let fuel_consumed = (max_fuel
                    - unsafe { **library.get::<*const u64>(b"__fuel_remaining")? })
                .min(max_fuel + 1);
                let runtime_signature =
                    unsafe { **library.get::<*const u64>(b"__runtime_signature")? };

                let solution = serde_json::to_string(&solution)?;

                let output_data = OutputData {
                    nonce,
                    runtime_signature,
                    fuel_consumed,
                    solution,
                    #[cfg(target_arch = "x86_64")]
                    cpu_arch: CPUArchitecture::AMD64,
                    #[cfg(target_arch = "aarch64")]
                    cpu_arch: CPUArchitecture::ARM64,
                };
                fs::write(&output_file, jsonify(&output_data))?;
                Ok(())
            };
            let result = solve_challenge_fn(&challenge, &save_solution_fn, hyperparameters);
            if !output_file.exists() {
                save_solution_fn(&$c::Solution::new())?;
            }
            result
        }};

        ($c:ident, gpu) => {{
            let track_id = if settings.track_id.starts_with('"') && settings.track_id.ends_with('"')
            {
                settings.track_id.clone()
            } else {
                format!(r#""{}""#, settings.track_id)
            };
            let track = serde_json::from_str(&track_id).map_err(|_| {
                anyhow::anyhow!(
                    "Failed to parse track_id '{}' as {}::Track",
                    settings.track_id,
                    stringify!($c)
                )
            })?;

            if ptx_path.is_none() {
                panic!("PTX file is required for GPU challenges.");
            }
            let ptx_path = ptx_path.unwrap();
            // library function may exit 87 if it runs out of fuel
            let solve_challenge_fn = unsafe {
                library.get::<fn(
                    &$c::Challenge,
                    save_solution: &dyn Fn(&$c::Solution) -> anyhow::Result<()>,
                    Option<String>,
                    Arc<CudaModule>,
                    Arc<CudaStream>,
                    &cudaDeviceProp,
                ) -> Result<()>>(b"entry_point")?
            };

            let gpu_fuel_scale = 20; // scale fuel to loosely align with CPU
            let ptx_content = std::fs::read_to_string(&ptx_path)
                .map_err(|e| anyhow!("Failed to read PTX file: {}", e))?;
            let max_fuel_hex = format!("0x{:016x}", max_fuel * gpu_fuel_scale);
            let modified_ptx = ptx_content.replace("0xdeadbeefdeadbeef", &max_fuel_hex);

            let num_gpus = CudaContext::device_count()?;
            if num_gpus == 0 {
                panic!("No CUDA devices found");
            }
            let gpu_device = gpu_device.unwrap_or((nonce % num_gpus as u64) as usize);
            let ptx = Ptx::from_src(modified_ptx);
            let ctx = CudaContext::new(gpu_device)?;
            ctx.set_blocking_synchronize()?;
            let module = ctx.load_module(ptx)?;
            let stream = ctx.fuel_check_stream();
            let prop = get_device_prop(gpu_device as i32)?;

            let challenge = $c::Challenge::generate_instance(
                &seed,
                &track,
                module.clone(),
                stream.clone(),
                &prop,
            )?;

            let initialize_kernel = module.load_function("initialize_kernel")?;

            let cfg = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (1, 1, 1),
                shared_mem_bytes: 0,
            };

            unsafe {
                stream
                    .launch_builder(&initialize_kernel)
                    .arg(&(u64::from_be_bytes(seed[8..16].try_into().unwrap())))
                    .launch(cfg)?;
            }

            let save_solution_fn = |solution: &$c::Solution| -> Result<()> {
                stream.synchronize()?;
                ctx.synchronize()?;

                let mut fuel_usage = stream.alloc_zeros::<u64>(1)?;
                let mut signature = stream.alloc_zeros::<u64>(1)?;
                let mut error_stat = stream.alloc_zeros::<u64>(1)?;

                let finalize_kernel = module.load_function("finalize_kernel")?;

                let cfg = LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                };

                unsafe {
                    stream
                        .launch_builder(&finalize_kernel)
                        .arg(&mut fuel_usage)
                        .arg(&mut signature)
                        .arg(&mut error_stat)
                        .launch(cfg)?;
                }

                let gpu_fuel_consumed = stream.memcpy_dtov(&fuel_usage)?[0] / gpu_fuel_scale;
                let cpu_fuel_consumed =
                    max_fuel - unsafe { **library.get::<*const u64>(b"__fuel_remaining")? };
                let fuel_consumed = (gpu_fuel_consumed + cpu_fuel_consumed).min(max_fuel + 1);

                let gpu_runtime_signature = stream.memcpy_dtov(&signature)?[0];
                let cpu_runtime_signature =
                    unsafe { **library.get::<*const u64>(b"__runtime_signature")? };
                let runtime_signature = gpu_runtime_signature ^ cpu_runtime_signature;

                let solution = serde_json::to_string(&solution)?;

                let output_data = OutputData {
                    nonce,
                    runtime_signature,
                    fuel_consumed,
                    solution,
                    #[cfg(target_arch = "x86_64")]
                    cpu_arch: CPUArchitecture::AMD64,
                    #[cfg(target_arch = "aarch64")]
                    cpu_arch: CPUArchitecture::ARM64,
                };
                fs::write(&output_file, jsonify(&output_data))?;
                Ok(())
            };
            let result = solve_challenge_fn(
                &challenge,
                &save_solution_fn,
                hyperparameters,
                module.clone(),
                stream.clone(),
                &prop,
            );
            if !output_file.exists() {
                save_solution_fn(&$c::Solution::new())?;
            }
            result
        }};

        // Sub-instance challenges (c009). Without --sub-instance this is the parent: it splits
        // the fuel budget by the challenge's weights, re-runs this binary once per sub-instance,
        // sequentially, and combines the children's records into <nonce>.json. With
        // --sub-instance it is the child: it runs one sub-instance against its own cap and
        // writes a record file. The parent creates no CUDA context.
        ($c:ident, gpu, sub_instances) => {{
            let track_id = if settings.track_id.starts_with('"') && settings.track_id.ends_with('"')
            {
                settings.track_id.clone()
            } else {
                format!(r#""{}""#, settings.track_id)
            };
            let track: $c::Track = serde_json::from_str(&track_id).map_err(|_| {
                anyhow::anyhow!(
                    "Failed to parse track_id '{}' as {}::Track",
                    settings.track_id,
                    stringify!($c)
                )
            })?;
            let ptx_path =
                ptx_path.ok_or_else(|| anyhow!("PTX file is required for GPU challenges."))?;
            let gpu_fuel_scale: u64 = 20; // same scale as the single GPU path

            match sub_instance {
                None => {
                    use std::os::unix::process::CommandExt;
                    use sub_instances::{ChildExit, EXIT_OUT_OF_FUEL, EXIT_OUT_OF_MEMORY};

                    let weights = $c::Challenge::sub_instance_fuel_weights(&seed, &track)?;
                    // The verifier expects NUM_SUB_INSTANCES solutions.
                    anyhow::ensure!(
                        weights.len() == $c::NUM_SUB_INSTANCES,
                        "{} returned {} sub-instance weights, expected NUM_SUB_INSTANCES = {}",
                        stringify!($c),
                        weights.len(),
                        $c::NUM_SUB_INSTANCES
                    );
                    let caps = sub_instances::split_fuel(max_fuel, &weights)?;

                    // device_count only: the parent holds no GPU memory while children run.
                    let num_gpus = CudaContext::device_count()?;
                    if num_gpus == 0 {
                        return Err(anyhow!("No CUDA devices found"));
                    }
                    let gpu_device = gpu_device.unwrap_or((nonce % num_gpus as u64) as usize);

                    // Removed on drop: on success, on every `?`/return below, and on unwind.
                    let scratch = sub_instances::ScratchDir::create(nonce)?;
                    let exe = std::env::current_exe()?;
                    // calc_seed hashes jsonify(&settings), so the child derives the same seed.
                    let settings_json = jsonify(&settings);
                    let empty_solution = serde_json::to_string(&$c::Solution::new())?;
                    let parent_pid = std::process::id() as libc::pid_t;

                    let mut resolved = Vec::with_capacity(caps.len());
                    for (i, &cap) in caps.iter().enumerate() {
                        let record_path = scratch.path().join(format!("sub{}.json", i));
                        // An earlier child knows the scratch path and could plant this file.
                        sub_instances::clear_record(&record_path)?;
                        let args = sub_instances::child_args(&sub_instances::ChildSpec {
                            settings: &settings_json,
                            rand_hash: &rand_hash,
                            nonce,
                            binary: &library_path,
                            ptx: &ptx_path,
                            hyperparameters: hyperparameters.as_deref(),
                            gpu: gpu_device,
                            sub_index: i,
                            cap,
                            record_path: &record_path,
                        });
                        let mut cmd = std::process::Command::new(&exe);
                        cmd.args(&args);
                        // Runs in the forked child before exec: async-signal-safe calls only
                        // (prctl, getppid, _exit), no allocation. PR_SET_PDEATHSIG fires when
                        // the forking *thread* exits; this loop runs on the main thread. The
                        // getppid check covers a parent that died before prctl ran.
                        unsafe {
                            cmd.pre_exec(move || {
                                if libc::prctl(
                                    libc::PR_SET_PDEATHSIG,
                                    libc::SIGKILL as libc::c_ulong,
                                ) != 0
                                {
                                    libc::_exit(1);
                                }
                                if libc::getppid() != parent_pid {
                                    libc::_exit(1);
                                }
                                Ok(())
                            });
                        }
                        // stdout and stderr are inherited.
                        let status = cmd.status()?;
                        let exit = match status.code() {
                            Some(code) => ChildExit::Code(code),
                            None => ChildExit::Signal,
                        };
                        let exit_str = match exit {
                            ChildExit::Code(code) => code.to_string(),
                            ChildExit::Signal => "signal".to_string(),
                        };
                        let timed_out = matches!(
                            exit,
                            ChildExit::Code(code)
                                if code == EXIT_OUT_OF_FUEL || code == EXIT_OUT_OF_MEMORY
                        );
                        let (c_i, g_i) = sub_instances::initial_signatures(&seed, i);
                        let outcome = sub_instances::read_record(&record_path).and_then(|record| {
                            sub_instances::resolve_sub_instance(
                                exit,
                                record,
                                cap,
                                c_i ^ g_i,
                                &empty_solution,
                            )
                        });
                        match outcome {
                            Ok(record) => {
                                eprintln!(
                                    "sub-instance {}: exit={}, cap={}, fuel={}, complete={}, timed_out={}",
                                    i, exit_str, cap, record.fuel_consumed, record.complete, timed_out
                                );
                                resolved.push(record);
                            }
                            Err(e) => {
                                eprintln!(
                                    "sub-instance {}: exit={}, cap={}, fuel=none, complete=false, timed_out={}",
                                    i, exit_str, cap, timed_out
                                );
                                return Err(e.context(format!("sub-instance {} failed", i)));
                            }
                        }
                    }

                    // Each record's solution must parse as one Solution (exit 84 otherwise).
                    let solution = sub_instances::solutions_json::<$c::Solution>(&resolved)?;
                    let (fuel_consumed, runtime_signature) =
                        sub_instances::combine(&seed, &caps, &resolved);
                    let output_data = OutputData {
                        nonce,
                        runtime_signature,
                        fuel_consumed,
                        solution,
                        #[cfg(target_arch = "x86_64")]
                        cpu_arch: CPUArchitecture::AMD64,
                        #[cfg(target_arch = "aarch64")]
                        cpu_arch: CPUArchitecture::ARM64,
                    };
                    fs::write(&output_file, jsonify(&output_data))?;
                    drop(scratch);
                    Ok(())
                }

                Some(sub) => {
                    let sub_index = sub.index;
                    let cap = sub.fuel;

                    // library function may exit 87 if it runs out of fuel
                    let solve_challenge_fn = unsafe {
                        library.get::<fn(
                            &$c::Challenge,
                            save_solution: &dyn Fn(&$c::Solution) -> anyhow::Result<()>,
                            Option<String>,
                            Arc<CudaModule>,
                            Arc<CudaStream>,
                            &cudaDeviceProp,
                        ) -> Result<()>>(b"entry_point")?
                    };

                    // Overwrite the preamble's max_fuel / seed[0..8] with this sub-instance's.
                    let (c_i, g_i) = sub_instances::initial_signatures(&seed, sub_index);
                    unsafe { *fuel_remaining_ptr = cap };
                    unsafe { *runtime_signature_ptr = c_i };

                    let gpu_fuel_limit = cap.checked_mul(gpu_fuel_scale).ok_or_else(|| {
                        anyhow!(
                            "sub-instance fuel cap {} overflows the GPU fuel limit (x{})",
                            cap,
                            gpu_fuel_scale
                        )
                    })?;
                    let ptx_content = std::fs::read_to_string(&ptx_path)
                        .map_err(|e| anyhow!("Failed to read PTX file: {}", e))?;
                    let max_fuel_hex = format!("0x{:016x}", gpu_fuel_limit);
                    let modified_ptx = ptx_content.replace("0xdeadbeefdeadbeef", &max_fuel_hex);

                    let num_gpus = CudaContext::device_count()?;
                    if num_gpus == 0 {
                        return Err(anyhow!("No CUDA devices found"));
                    }
                    let gpu_device = gpu_device.unwrap_or((nonce % num_gpus as u64) as usize);
                    let ptx = Ptx::from_src(modified_ptx);
                    let ctx = CudaContext::new(gpu_device)?;
                    ctx.set_blocking_synchronize()?;
                    let module = ctx.load_module(ptx)?;
                    // Generation runs on the unmetered default stream; the algorithm gets the
                    // fuel_check_stream, as in the single GPU path.
                    let gen_stream = ctx.default_stream();
                    let stream = ctx.fuel_check_stream();
                    let prop = get_device_prop(gpu_device as i32)?;

                    let mut challenges = $c::Challenge::generate_sub_instances(
                        &seed,
                        &track,
                        &[sub_index],
                        module.clone(),
                        gen_stream.clone(),
                        &prop,
                    )?;
                    if challenges.len() != 1 {
                        return Err(anyhow!(
                            "expected 1 generated sub-instance, got {}",
                            challenges.len()
                        ));
                    }
                    let challenge = challenges.pop().unwrap();

                    // cudarc's pending host-side (cuBLAS/cuDNN) fuel. cudarc exports this
                    // atomic, but its Rust accessor is private.
                    extern "C" {
                        static __cudarc_fuel_used: std::sync::atomic::AtomicU64;
                    }

                    gen_stream.synchronize()?;
                    // cuBLAS accumulates host-side fuel even on an unmetered stream.
                    // Discard generation's pending charge before the first checked
                    // launch transfers it into the solver's GPU fuel counter.
                    unsafe {
                        __cudarc_fuel_used.store(0, std::sync::atomic::Ordering::Relaxed);
                    }

                    let initialize_kernel = module.load_function("initialize_kernel")?;
                    let cfg = LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (1, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    unsafe {
                        stream
                            .launch_builder(&initialize_kernel)
                            .arg(&g_i)
                            .launch(cfg)?;
                    }

                    // (consumed fuel, signature, GPU errorstat) so far. finalize_kernel runs on
                    // the unmetered default stream: on the fuel_check_stream, cudarc's
                    // post-launch check returns TIG_ERROR_OUT_OF_FUEL once gbl_ERRORSTAT is set
                    // (only initialize_kernel clears it), which would fail the child after any
                    // GPU overrun. The pending host-side fuel goes in as the input value, as
                    // cudarc's perform_fuel_check does via take_fuel_used(), so it is charged once.
                    let finalize = || -> Result<(u64, u64, u64)> {
                        ctx.synchronize()?;

                        let pending_fuel = unsafe {
                            __cudarc_fuel_used.swap(0, std::sync::atomic::Ordering::Relaxed)
                        };
                        let mut fuel_usage = gen_stream.memcpy_stod(&[pending_fuel])?;
                        let mut signature = gen_stream.alloc_zeros::<u64>(1)?;
                        let mut error_stat = gen_stream.alloc_zeros::<u64>(1)?;
                        let finalize_kernel = module.load_function("finalize_kernel")?;
                        unsafe {
                            gen_stream
                                .launch_builder(&finalize_kernel)
                                .arg(&mut fuel_usage)
                                .arg(&mut signature)
                                .arg(&mut error_stat)
                                .launch(cfg)?;
                        }

                        let gpu_fuel_consumed =
                            gen_stream.memcpy_dtov(&fuel_usage)?[0] / gpu_fuel_scale;
                        // Overdrawn (negative) counter counts as cap + 1, as in the single path.
                        let cpu_fuel_consumed = sub_instances::cpu_fuel_consumed(cap, unsafe {
                            std::ptr::read_volatile(fuel_remaining_ptr as *const u64)
                        });
                        let consumed = gpu_fuel_consumed.saturating_add(cpu_fuel_consumed);

                        let gpu_runtime_signature = gen_stream.memcpy_dtov(&signature)?[0];
                        let cpu_runtime_signature = unsafe {
                            std::ptr::read_volatile(runtime_signature_ptr as *const u64)
                        };
                        let errorstat = gen_stream.memcpy_dtov(&error_stat)?[0];
                        Ok((
                            consumed,
                            gpu_runtime_signature ^ cpu_runtime_signature,
                            errorstat,
                        ))
                    };

                    // Last accepted solution (serde_json), for the final record.
                    let last_saved: std::cell::RefCell<Option<String>> =
                        std::cell::RefCell::new(None);
                    let save_solution_fn = |solution: &$c::Solution| -> Result<()> {
                        let (consumed, runtime_signature, errorstat) = finalize()?;
                        // Reject saves computed past the cap or after a GPU out-of-fuel.
                        // errorstat also catches GPU fuel in [cap*20, cap*20 + 19], which the
                        // /20 truncation would let through.
                        if errorstat == 0 && consumed <= cap {
                            let solution = serde_json::to_string(&solution)?;
                            sub_instances::write_record_atomic(
                                &sub.output,
                                &sub_instances::SubInstanceRecord {
                                    solution: solution.clone(),
                                    fuel_consumed: consumed,
                                    runtime_signature,
                                    complete: false,
                                },
                            )?;
                            *last_saved.borrow_mut() = Some(solution);
                        }
                        Ok(())
                    };

                    let result = panic::catch_unwind(panic::AssertUnwindSafe(|| {
                        solve_challenge_fn(
                            &challenge,
                            &save_solution_fn,
                            hyperparameters,
                            module.clone(),
                            stream.clone(),
                            &prop,
                        )
                    }));
                    match result {
                        Ok(Ok(())) => {}
                        Ok(Err(e)) => eprintln!("Algorithm error (sub-instance {}): {}", sub_index, e),
                        Err(_) => eprintln!("Algorithm panicked (sub-instance {})", sub_index),
                    }

                    let (consumed, runtime_signature, errorstat) = finalize()?;
                    let fuel_consumed = if errorstat != 0 {
                        cap.saturating_add(1)
                    } else {
                        consumed.min(cap.saturating_add(1))
                    };
                    let solution = match last_saved.into_inner() {
                        Some(solution) => solution,
                        None => serde_json::to_string(&$c::Solution::new())?,
                    };
                    sub_instances::write_record_atomic(
                        &sub.output,
                        &sub_instances::SubInstanceRecord {
                            solution,
                            fuel_consumed,
                            runtime_signature,
                            complete: true,
                        },
                    )?;
                    Ok(())
                }
            }
        }};
    }

    match settings.challenge_id.as_str() {
        "c001" => {
            #[cfg(not(feature = "c001"))]
            panic!("tig-runtime was not compiled with '--features c001'");
            #[cfg(feature = "c001")]
            dispatch_challenge!(c001, cpu)
        }
        "c002" => {
            #[cfg(not(feature = "c002"))]
            panic!("tig-runtime was not compiled with '--features c002'");
            #[cfg(feature = "c002")]
            dispatch_challenge!(c002, cpu)
        }
        "c003" => {
            #[cfg(not(feature = "c003"))]
            panic!("tig-runtime was not compiled with '--features c003'");
            #[cfg(feature = "c003")]
            dispatch_challenge!(c003, cpu)
        }
        "c004" => {
            #[cfg(not(feature = "c004"))]
            panic!("tig-runtime was not compiled with '--features c004'");
            #[cfg(feature = "c004")]
            dispatch_challenge!(c004, gpu)
        }
        "c005" => {
            #[cfg(not(feature = "c005"))]
            panic!("tig-runtime was not compiled with '--features c005'");
            #[cfg(feature = "c005")]
            dispatch_challenge!(c005, gpu)
        }
        "c006" => {
            #[cfg(not(feature = "c006"))]
            panic!("tig-runtime was not compiled with '--features c006'");
            #[cfg(feature = "c006")]
            dispatch_challenge!(c006, gpu)
        }
        "c007" => {
            #[cfg(not(feature = "c007"))]
            panic!("tig-runtime was not compiled with '--features c007'");
            #[cfg(feature = "c007")]
            dispatch_challenge!(c007, cpu)
        }
        "c008" => {
            #[cfg(not(feature = "c008"))]
            panic!("tig-runtime was not compiled with '--features c008'");
            #[cfg(feature = "c008")]
            dispatch_challenge!(c008, cpu)
        }
        "c009" => {
            #[cfg(not(feature = "c009"))]
            panic!("tig-runtime was not compiled with '--features c009'");
            #[cfg(feature = "c009")]
            dispatch_challenge!(c009, gpu, sub_instances)
        }
        _ => panic!("Unsupported challenge"),
    }
}

fn load_settings(settings: &str) -> BenchmarkSettings {
    let settings = if settings.ends_with(".json") {
        fs::read_to_string(settings).unwrap_or_else(|_| {
            eprintln!("Failed to read settings file: {}", settings);
            std::process::exit(1);
        })
    } else {
        settings.to_string()
    };

    dejsonify::<BenchmarkSettings>(&settings).unwrap_or_else(|_| {
        eprintln!("Failed to parse settings");
        std::process::exit(1);
    })
}

fn load_hyperparameters(hyperparameters: &str) -> String {
    let hyperparameters = if hyperparameters.ends_with(".json") {
        fs::read_to_string(hyperparameters).unwrap_or_else(|_| {
            eprintln!("Failed to read hyperparameters file: {}", hyperparameters);
            std::process::exit(1);
        })
    } else {
        hyperparameters.to_string()
    };

    // validate it is valid JSON
    let _ = dejsonify::<Map<String, Value>>(&hyperparameters).unwrap_or_else(|_| {
        eprintln!("Failed to parse hyperparameters as JSON");
        std::process::exit(1);
    });
    hyperparameters
}

pub fn load_module(path: &PathBuf) -> Result<Library> {
    let res = panic::catch_unwind(|| unsafe { Library::new(path) });

    match res {
        Ok(lib_result) => lib_result.map_err(|e| anyhow!(e.to_string())),
        Err(_) => Err(anyhow!("Failed to load module")),
    }
}
