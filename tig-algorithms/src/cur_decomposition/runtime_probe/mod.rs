// TIG's UI uses the pattern `tig_challenges::<challenge_name>` to automatically detect your algorithm's challenge
//
// TEST-ONLY algorithm. It exists so the runtime and acceptance tests can drive timeouts,
// out-of-fuel and abort paths through hyperparameters. It is not a real solver.
use anyhow::{anyhow, Result};
use cudarc::{
    driver::{safe::LaunchConfig, CudaModule, CudaStream, PushKernelArg},
    runtime::sys::cudaDeviceProp,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::sync::Arc;
use tig_challenges::cur_decomposition::*;

fn default_iters() -> u64 {
    1_048_576
}

fn default_max_launches() -> u64 {
    1_000_000
}

#[derive(Serialize, Deserialize)]
pub struct Hyperparameters {
    /// save_only | cpu_burn | cpu_burn_nosave | gpu_burn_then_save | cpu_gpu_overrun | abort
    pub mode: String,
    /// Apply `mode` only to sub-instances with this target_k (all when absent).
    #[serde(default)]
    pub target_k: Option<i32>,
    /// Loop iterations per thread in each probe_spin_kernel launch (gpu_burn_then_save only).
    #[serde(default = "default_iters")]
    pub iters: u64,
    /// Give up after this many successful launches (gpu_burn_then_save only).
    #[serde(default = "default_max_launches")]
    pub max_launches: u64,
    /// probe_spin_kernel launches in cpu_gpu_overrun.
    #[serde(default)]
    pub gpu_launches: u64,
    /// cpu_burn_step calls in cpu_gpu_overrun.
    #[serde(default)]
    pub cpu_steps: u64,
}

pub fn help() {
    println!("Test-only algorithm for runtime tests. Not a solver.");
    println!("Hyperparameters:");
    println!("  mode: save_only | cpu_burn | cpu_burn_nosave | gpu_burn_then_save | abort");
    println!("  (cpu_gpu_overrun: save A, gpu_launches spin launches, cpu_steps burn steps, save B)");
    println!("  gpu_launches, cpu_steps: optional (default 0); used by cpu_gpu_overrun");
    println!("  target_k: optional; modes other than save_only apply only to sub-instances with this target_k");
    println!("  iters: optional (default 1048576); spin iterations per launch in gpu_burn_then_save");
    println!("  max_launches: optional (default 1000000); launch cap in gpu_burn_then_save");
}

fn save_range(
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    k: i32,
    start: i32,
) -> Result<()> {
    let idxs: Vec<i32> = (start..start + k).collect();
    save_solution(&Solution {
        c_idxs: idxs.clone(),
        r_idxs: idxs,
    })
}

/// One burn step. Not inlined: the fuel instrumentation commits CPU fuel and exits 87 only when
/// an instrumented function returns, so a loop without calls adds fuel forever and is never stopped.
#[inline(never)]
fn cpu_burn_step(x: u64) -> u64 {
    let y = x
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    y ^ (y >> 17)
}

fn cpu_burn_steps(steps: u64) {
    let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
    for _ in 0..steps {
        x = std::hint::black_box(cpu_burn_step(std::hint::black_box(x)));
    }
}

fn cpu_burn_loop() -> ! {
    let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
    loop {
        x = std::hint::black_box(cpu_burn_step(std::hint::black_box(x)));
    }
}

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
    module: Arc<CudaModule>,
    stream: Arc<CudaStream>,
    _prop: &cudaDeviceProp,
) -> anyhow::Result<()> {
    let hp = match hyperparameters {
        Some(hp) => serde_json::from_value::<Hyperparameters>(Value::Object(hp.clone()))
            .map_err(|e| anyhow!("Failed to parse hyperparameters: {}", e))?,
        None => Hyperparameters {
            mode: "save_only".to_string(),
            target_k: None,
            iters: default_iters(),
            max_launches: default_max_launches(),
            gpu_launches: 0,
            cpu_steps: 0,
        },
    };
    let k = challenge.target_k;
    let applies = hp.target_k.map_or(true, |t| t == challenge.target_k);
    let mode = if applies { hp.mode.as_str() } else { "save_only" };

    match mode {
        "save_only" => {
            save_range(save_solution, k, 0)?;
            Ok(())
        }
        "cpu_burn" => {
            save_range(save_solution, k, 0)?;
            cpu_burn_loop()
        }
        "cpu_burn_nosave" => cpu_burn_loop(),
        "gpu_burn_then_save" => {
            save_range(save_solution, k, 0)?;
            let spin = module.load_function("probe_spin_kernel")?;
            let mut sink = stream.alloc_zeros::<f32>(32)?;
            let cfg = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut launches: u64 = 0;
            loop {
                if launches >= hp.max_launches {
                    eprintln!(
                        "runtime_probe: no gpu out-of-fuel after {} launches",
                        launches
                    );
                    return Err(anyhow!(
                        "no gpu out-of-fuel after {} launches",
                        launches
                    ));
                }
                let res = unsafe {
                    stream
                        .launch_builder(&spin)
                        .arg(&hp.iters)
                        .arg(&mut sink)
                        .launch(cfg)
                };
                if res.is_err() {
                    break;
                }
                launches += 1;
            }
            eprintln!("runtime_probe: gpu out of fuel after {} launches", launches);
            save_range(save_solution, k, 1)?;
            Ok(())
        }
        "cpu_gpu_overrun" => {
            save_range(save_solution, k, 0)?;
            let spin = module.load_function("probe_spin_kernel")?;
            let mut sink = stream.alloc_zeros::<f32>(32)?;
            let cfg = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            for _ in 0..hp.gpu_launches {
                let res = unsafe {
                    stream
                        .launch_builder(&spin)
                        .arg(&hp.iters)
                        .arg(&mut sink)
                        .launch(cfg)
                };
                if res.is_err() {
                    eprintln!("runtime_probe: unexpected gpu out-of-fuel in cpu_gpu_overrun");
                    return Err(anyhow!("unexpected gpu out-of-fuel in cpu_gpu_overrun"));
                }
            }
            cpu_burn_steps(hp.cpu_steps);
            eprintln!("runtime_probe: cpu_gpu_overrun done");
            save_range(save_solution, k, 1)?;
            Ok(())
        }
        "abort" => std::process::abort(),
        other => Err(anyhow!("Unknown mode: {}", other)),
    }
}
