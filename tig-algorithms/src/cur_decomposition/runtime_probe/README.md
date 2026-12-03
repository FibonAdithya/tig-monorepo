# runtime_probe

Test-only algorithm for the c009 runtime acceptance tests (`tig-runtime/tests/sub_instances_acceptance.py`).
It is not a solver. Hyperparameters are JSON; omit them entirely for `save_only`.

| mode | behaviour |
|---|---|
| `save_only` | save A (`0..k`) and return |
| `cpu_burn` | save A, then call `cpu_burn_step` in an endless loop (ends in exit 87) |
| `cpu_burn_nosave` | the same loop with no save |
| `gpu_burn_then_save` | save A, launch `probe_spin_kernel` until a launch fails (GPU out of fuel), then save B (`1..=k`) |
| `cpu_gpu_overrun` | save A, launch `probe_spin_kernel` exactly `gpu_launches` times (a failed launch prints `unexpected gpu out-of-fuel` and returns Err), call `cpu_burn_step` `cpu_steps` times, print `runtime_probe: cpu_gpu_overrun done`, save B |
| `abort` | `std::process::abort()` |

Other keys: `target_k` (apply the mode only to the sub-instance with this target_k), `iters`
(spin iterations per launch, default 1048576), `max_launches` (cap for `gpu_burn_then_save`).
