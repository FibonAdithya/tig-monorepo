#!/usr/bin/env python3
"""End-to-end acceptance tests for the c009 sub-instance runtime (tig-runtime + tig-verifier).

Usage: sub_instances_acceptance.py <tig-runtime> <tig-verifier> <lib-folder>

<lib-folder> is tig-algorithms/lib (or tig-algorithms/lib/cur_decomposition). Algorithms used:
runtime_probe, simple_rand, sketchy, built beforehand with build_algorithm. Needs a GPU. Standard
library only. Env CASES=a,b runs only those cases. Each case prints `PASS <name>` or `FAIL <name>: <detail>`; exit 1 if any failed.

Calibrated values (MEASURED on tig-gpu, T4, nonce 0, track m=2000,n=2000,poly=true, rand_hash accept):
  k-list (len(c_idxs) per sub-instance, from a save_only run): [63, 87, 60, 66, 53, 262, 154, 236]
  gpu_burn_then_save, sub-instance 0 (k=63), iters=1048576: 4194963 instrumented fuel per launch,
    save_only fuel f0_0 = 173. Target cap_0 = f0_0 + 12.5 * 4194963 = 52437212, so
    --fuel = ceil(cap_0 * sum(k) / k_0) -> 816522278 here (816522298 in Task 5), GPU limit trips after 13 launches.
    The script re-derives --fuel from the save_only run (same formula) and checks n >= 2.
  generation_not_charged: GEN_FUEL_MAX (threshold T) is recorded next to its definition below.
  fuel_below_n: --fuel 5 gives caps [0,0,0,0,0,1,0,4] (MEASURED).
combined_overrun_save_rejected (probe mode cpu_gpu_overrun), MEASURED nonce 0, j=0, k_j=63:
  calibration runs at --fuel 1e11: 20 launches alone -> fuel 83899618 (4194972.2 per launch,
  f0=173); 10,000,000 cpu steps alone -> fuel 260001857 (26.0002 per step). With target
  cap_j = 139832408 (GPU part = 60% of cap) and cpu_steps = 3226880 (60% of cap), --fuel
  2177390359: GPU alone 60%, CPU alone 60%, sum 120% of cap_j. The script re-derives these.
fuel_below_n: owner decision, each solution is empty or A; fuel == cap+1 and timed_out for all.
"""
import base64
import glob
import gzip
import json
import math
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time

SETTINGS = json.dumps({
    "algorithm_id": "", "challenge_id": "c009", "track_id": "m=2000,n=2000,poly=true",
    "block_id": "", "player_id": "",
})
RAND_HASH = "accept"
NUM_SUB = 8
DEFAULT_FUEL = 2_000_000_000  # tig-runtime/src/main.rs default
BIG_FUEL = 100_000_000_000  # real algorithms and save_only runs
# A CPU-burn child with the default 2e9 fuel should time out in seconds; a run longer than this
# means the CPU fuel limit never fired.
CPU_RUN_TIMEOUT = 120
GPU_ITERS = 1_048_576
# Instrumented GPU fuel per probe_spin_kernel launch at GPU_ITERS (calibrated, see header).
GPU_FUEL_PER_LAUNCH = 4_194_963
GPU_TARGET_LAUNCHES = 12.5
# Threshold T for generation_not_charged (save_only, --fuel 1e11, nonce 0), MEASURED on tig-gpu:
#   with the __cudarc_fuel_used reset (HEAD): per-sub-instance fuel
#     [173, 194, 161, 160, 158, 344, 237, 315]  (max 344)
#   without the reset (mutation, line removed): [93000173, 142000194, 186000161, 253000160,
#     303000158, 357000344, 365000237, 431000315]  (min 93000173; generation's cuBLAS fuel is
#     charged to the solver)
# T = 1,000,000 lies between max-with (344) and min-without (93,000,173), with margin on both sides.
GEN_FUEL_MAX = 1_000_000

LINE_RE = re.compile(
    r"^sub-instance (\d+): exit=(\S+), cap=(\d+), fuel=(\S+), complete=(\S+), timed_out=(\S+)$")

RT = VF = LIBDIR = None
WORK = None
RESULTS = []


# ---------------------------------------------------------------- helpers

def alg_paths(name):
    return (os.path.join(LIBDIR, "amd64", name + ".so"), os.path.join(LIBDIR, "ptx", name + ".ptx"))


class Run:
    pass


def runtime_cmd(alg, nonce, fuel, out, hp):
    so, ptx = alg_paths(alg)
    cmd = [RT, SETTINGS, RAND_HASH, str(nonce), so, "--ptx", ptx, "--output", out]
    if fuel is not None:
        cmd += ["--fuel", str(fuel)]
    if hp is not None:
        cmd += ["--hyperparameters", json.dumps(hp)]
    return cmd


def parse_lines(stderr):
    lines = {}
    for l in stderr.splitlines():
        m = LINE_RE.match(l.strip())
        if m:
            i = int(m.group(1))
            fuel = None if m.group(4) == "none" else int(m.group(4))
            lines[i] = dict(exit=m.group(2), cap=int(m.group(3)), fuel=fuel,
                            complete=m.group(5) == "true", timed_out=m.group(6) == "true")
    return lines


_dir_counter = [0]


def fresh_dir(tag):
    _dir_counter[0] += 1
    d = os.path.join(WORK, "%02d-%s" % (_dir_counter[0], tag))
    os.makedirs(d)
    return d


def scratch_env(tag):
    """(dir, env): a fresh per-case TMPDIR, so the scratch-dir check sees only this case's runtime."""
    d = fresh_dir(tag + "-tmp")
    return d, dict(os.environ, TMPDIR=d)


def need_no_scratch_left(tmpdir, nonces):
    left = sorted(e for e in os.listdir(tmpdir)
                  if any(e.startswith("tig-runtime-%d-" % n) for n in nonces))
    need(not left, "scratch dirs left in %s after the runtime exited: %s" % (tmpdir, left))


def run_rt(alg, nonce, fuel, hp, tag, timeout=900, out=None, env=None):
    r = Run()
    r.out = out or fresh_dir(tag)
    r.cmd = runtime_cmd(alg, nonce, fuel, r.out, hp)
    r.alg, r.nonce = alg, nonce
    t0 = time.time()
    try:
        p = subprocess.run(r.cmd, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        raise AssertionError("runtime still running after %d s (limit never fired?): %s" % (timeout, tag))
    r.wall = time.time() - t0
    r.rc, r.stdout, r.stderr = p.returncode, p.stdout, p.stderr
    r.lines = parse_lines(r.stderr)
    r.json_path = os.path.join(r.out, "%d.json" % nonce)
    return r


def verify(r):
    """Run tig-verifier on r's output. Returns (rc, quality or None, text)."""
    _, ptx = alg_paths(r.alg)
    p = subprocess.run([VF, SETTINGS, RAND_HASH, str(r.nonce), r.json_path, "--ptx", ptx],
                       capture_output=True, text=True, timeout=900)
    q = None
    last = [l for l in p.stdout.splitlines() if l.strip()]
    if last and last[-1].startswith("quality:"):
        try:
            q = int(last[-1].split(":", 1)[1].strip().split()[0])
        except ValueError:
            q = None
    return p.returncode, q, (p.stdout + p.stderr)[-600:]


def decode_solution(b64):
    b = gzip.decompress(base64.b64decode(b64))
    kc = struct.unpack_from("<Q", b, 0)[0]
    c = list(struct.unpack_from("<%di" % kc, b, 8))
    kr = struct.unpack_from("<Q", b, 8 + 4 * kc)[0]
    r = list(struct.unpack_from("<%di" % kr, b, 16 + 4 * kc))
    return c, r


def load_solutions(r):
    o = json.load(open(r.json_path))
    return [decode_solution(s) for s in json.loads(o["solution"])]


def is_range(sol, k, start=0):
    want = list(range(start, start + k))
    return sol[0] == want and sol[1] == want


def is_empty(sol):
    return sol[0] == [] and sol[1] == []


def need(cond, msg):
    if not cond:
        raise AssertionError(msg)


def need_ok_run(r, what):
    need(r.rc == 0, "%s: runtime exit %d, stderr tail: %s" % (what, r.rc, r.stderr[-500:]))
    need(os.path.exists(r.json_path), "%s: %s missing" % (what, r.json_path))
    need(len(r.lines) == NUM_SUB, "%s: %d sub-instance lines, want %d" % (what, len(r.lines), NUM_SUB))


def need_verified(r, what):
    rc, q, txt = verify(r)
    need(rc == 0, "%s: verifier exit %d: %s" % (what, rc, txt))
    return q


# ---------------------------------------------------------------- setup

class Setup:
    pass


def find_setup():
    """Run save_only on nonces 0..9 until one has a sub-instance with a unique k."""
    S = Setup()
    for nonce in range(10):
        r = run_rt("runtime_probe", nonce, BIG_FUEL, None, "setup-n%d" % nonce)
        need_ok_run(r, "setup save_only nonce %d" % nonce)
        sols = load_solutions(r)
        ks = [len(c) for c, _ in sols]
        uniq = [i for i, k in enumerate(ks) if ks.count(k) == 1]
        if uniq:
            S.nonce, S.ks, S.j = nonce, ks, uniq[0]
            S.kj = ks[S.j]
            S.save_only = r
            S.f0 = r.lines[S.j]["fuel"]
            return S
    raise AssertionError("no nonce in 0..9 has a sub-instance with a unique k")


# ---------------------------------------------------------------- cases

def case_cpu_timeout_isolated(S, st):
    hp = {"mode": "cpu_burn", "target_k": S.kj}
    r = run_rt("runtime_probe", S.nonce, DEFAULT_FUEL, hp, "cpu-timeout", timeout=CPU_RUN_TIMEOUT)
    st["cpu_timeout"] = r
    need_ok_run(r, "cpu_burn")
    sols = load_solutions(r)
    need(len(sols) == NUM_SUB, "solution array has %d elements" % len(sols))
    for i, sol in enumerate(sols):
        need(is_range(sol, S.ks[i]),
             "sub-instance %d is not 0..%d (len c=%d r=%d)" % (i, S.ks[i], len(sol[0]), len(sol[1])))
    lj = r.lines[S.j]
    need(lj["timed_out"], "sub-instance %d not timed_out: %s" % (S.j, lj))
    need(lj["fuel"] == lj["cap"] + 1, "sub-instance %d fuel %s != cap+1 (%d)" % (S.j, lj["fuel"], lj["cap"] + 1))
    for i in range(NUM_SUB):
        if i == S.j:
            continue
        li = r.lines[i]
        need(li["exit"] == "0" and li["complete"] and not li["timed_out"],
             "sub-instance %d should be exit=0 complete timed_out=false: %s" % (i, li))
    need(sum(l["cap"] for l in r.lines.values()) == DEFAULT_FUEL,
         "caps sum to %d, want %d" % (sum(l["cap"] for l in r.lines.values()), DEFAULT_FUEL))
    need_verified(r, "cpu_burn")


def case_cpu_timeout_deterministic(S, st):
    a = st["cpu_timeout"]
    need(a.rc == 0, "first run did not succeed")
    b = run_rt("runtime_probe", S.nonce, DEFAULT_FUEL, {"mode": "cpu_burn", "target_k": S.kj}, "cpu-timeout-2",
                timeout=CPU_RUN_TIMEOUT)
    need(b.rc == 0, "second run exit %d: %s" % (b.rc, b.stderr[-400:]))
    da, db = open(a.json_path, "rb").read(), open(b.json_path, "rb").read()
    need(da == db, "0.json differs between two runs (%d vs %d bytes)" % (len(da), len(db)))


def case_timeout_no_save_scores_zero(S, st):
    r = run_rt("runtime_probe", S.nonce, DEFAULT_FUEL, {"mode": "cpu_burn_nosave", "target_k": S.kj}, "nosave",
              timeout=CPU_RUN_TIMEOUT)
    need_ok_run(r, "cpu_burn_nosave")
    sols = load_solutions(r)
    need(is_empty(sols[S.j]), "sub-instance %d not empty: %d cols" % (S.j, len(sols[S.j][0])))
    need(r.lines[S.j]["timed_out"], "sub-instance %d not timed_out: %s" % (S.j, r.lines[S.j]))
    need_verified(r, "cpu_burn_nosave")


def case_gpu_overlimit_save_rejected(S, st):
    cap_target = S.f0 + GPU_TARGET_LAUNCHES * GPU_FUEL_PER_LAUNCH
    fuel = math.ceil(cap_target * sum(S.ks) / S.kj)
    st["gpu_fuel"] = fuel
    hp = {"mode": "gpu_burn_then_save", "target_k": S.kj, "iters": GPU_ITERS}
    r = run_rt("runtime_probe", S.nonce, fuel, hp, "gpu-overlimit")
    need_ok_run(r, "gpu_burn_then_save (--fuel %d)" % fuel)
    m = re.search(r"runtime_probe: gpu out of fuel after (\d+) launches", r.stderr)
    need(m is not None, "no 'runtime_probe: gpu out of fuel after' line (no GPU limit hit); "
         "stderr tail: %s" % r.stderr[-400:])
    n = int(m.group(1))
    need(n >= 2, "GPU limit hit after n=%d launches (<2): recalibration needed (first launch failed?)" % n)
    st["gpu_launches"] = n
    lj = r.lines[S.j]
    need(lj["exit"] == "0" and not lj["timed_out"],
         "sub-instance %d should be exit=0, timed_out=false: %s" % (S.j, lj))
    sols = load_solutions(r)
    need(is_range(sols[S.j], S.kj, 0),
         "sub-instance %d is not solution A (0..%d); is B (1..=%d): %s" %
         (S.j, S.kj, S.kj, is_range(sols[S.j], S.kj, 1)))
    need_verified(r, "gpu_burn_then_save")
    print("  info: --fuel %d, GPU limit after %d launches, cap_j=%d fuel_j=%s" %
          (fuel, n, lj["cap"], lj["fuel"]))


def case_generation_not_charged(S, st):
    r = S.save_only
    fuels = [r.lines[i]["fuel"] for i in range(NUM_SUB)]
    print("  info: save_only per-sub-instance fuel %s (T=%d)" % (fuels, GEN_FUEL_MAX))
    need(all(f is not None for f in fuels), "missing fuel values: %s" % fuels)
    bad = [(i, f) for i, f in enumerate(fuels) if f >= GEN_FUEL_MAX]
    need(not bad, "fuel >= T=%d for sub-instances %s: generation was charged" % (GEN_FUEL_MAX, bad))


def split_fuel(budget, weights):
    """Mirror of tig-runtime sub_instances::split_fuel: floor(budget*w/sum), remainder on the last."""
    total = sum(weights)
    caps = [budget * w // total for w in weights]
    caps[-1] += budget - sum(caps)
    return caps


def case_fuel_below_n(S, st):
    r = run_rt("runtime_probe", S.nonce, 5, None, "fuel5")
    need_ok_run(r, "--fuel 5")
    want = split_fuel(5, S.ks)  # nonce 0: [0, 0, 0, 0, 0, 1, 0, 4]
    got = [r.lines[i]["cap"] for i in range(NUM_SUB)]
    need(got == want, "caps %s, want split_fuel(5, k-list) = %s" % (got, want))
    sols = load_solutions(r)
    need(len(sols) == NUM_SUB, "solution array has %d elements" % len(sols))
    for i in range(NUM_SUB):
        li = r.lines[i]
        need(li["timed_out"], "sub-instance %d not timed_out: %s" % (i, li))
        need(li["fuel"] == li["cap"] + 1, "sub-instance %d fuel %s != cap+1 (%d)" % (i, li["fuel"], li["cap"] + 1))
        need(is_empty(sols[i]) or is_range(sols[i], S.ks[i]),
             "sub-instance %d is neither empty nor 0..%d" % (i, S.ks[i]))
    need_verified(r, "--fuel 5")


def case_abort_fails_nonce(S, st):
    tmpdir, env = scratch_env("abort")
    r = run_rt("runtime_probe", S.nonce, DEFAULT_FUEL, {"mode": "abort", "target_k": S.kj}, "abort",
               env=env)
    need(r.rc == 84, "exit %d, want 84; stderr tail: %s" % (r.rc, r.stderr[-300:]))
    need(not os.path.exists(r.json_path), "%s exists after a signal-killed child" % r.json_path)
    left = os.listdir(r.out)
    need(not left, "output dir not empty: %s" % left)
    need_no_scratch_left(tmpdir, [S.nonce])


def scan_children():
    """PIDs whose cmdline contains both tig-runtime and --sub-instance (own process excluded)."""
    pids = []
    for p in glob.glob("/proc/[0-9]*/cmdline"):
        pid = int(p.split("/")[2])
        if pid == os.getpid():
            continue
        try:
            raw = open(p, "rb").read()
        except OSError:
            continue
        args = raw.split(b"\0")
        if any(b"tig-runtime" in a for a in args) and b"--sub-instance" in args:
            pids.append(pid)
    return pids


def case_parent_killed_kills_child(S, st):
    out = fresh_dir("pdeath")
    cmd = runtime_cmd("runtime_probe", S.nonce, 10_000_000_000_000, out,
                      {"mode": "cpu_burn", "target_k": S.kj})
    pre = scan_children()
    need(not pre, "children already running before start: %s" % pre)
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    leftovers = []
    try:
        time.sleep(5)
        need(p.poll() is None, "runtime exited early (rc %s) instead of burning" % p.returncode)
        kids = scan_children()
        need(kids, "no --sub-instance child running after 5 s (test would be vacuous)")
        os.kill(p.pid, signal.SIGKILL)
        p.wait()
        deadline = time.time() + 2
        alive = scan_children()
        while alive and time.time() < deadline:
            time.sleep(0.1)
            alive = scan_children()
        leftovers = alive
        need(not alive, "child pids %s still running 2 s after the parent was killed" % alive)
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
        for pid in scan_children():  # exact PIDs only, cleanup of orphans
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass


def case_concurrent_nonces_same_output(S, st):
    out = fresh_dir("concurrent")
    tmpdir, env = scratch_env("concurrent")
    n0, n1 = S.nonce, S.nonce + 1
    procs = []
    for n in (n0, n1):
        cmd = runtime_cmd("simple_rand", n, BIG_FUEL, out, None)
        procs.append((n, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                          env=env)))
    res = {}
    for n, p in procs:
        o, e = p.communicate(timeout=900)
        res[n] = (p.returncode, o, e)
    for n in (n0, n1):
        need(res[n][0] == 0, "nonce %d exit %d: %s" % (n, res[n][0], res[n][2][-400:]))
    files = sorted(os.listdir(out))
    want = sorted(["%d.json" % n0, "%d.json" % n1])
    need(files == want, "output folder holds %s, want %s" % (files, want))
    need_no_scratch_left(tmpdir, [n0, n1])
    for n in (n0, n1):
        r = Run()
        r.alg, r.nonce, r.out = "simple_rand", n, out
        r.json_path = os.path.join(out, "%d.json" % n)
        need(len(load_solutions(r)) == NUM_SUB, "nonce %d: wrong solution count" % n)
        need_verified(r, "nonce %d" % n)


def case_real_algorithm_deterministic(S, st):
    a = run_rt("simple_rand", S.nonce, BIG_FUEL, None, "real-det-1")
    b = run_rt("simple_rand", S.nonce, BIG_FUEL, None, "real-det-2")
    need(a.rc == 0 and b.rc == 0, "exit codes %d, %d: %s" % (a.rc, b.rc, (a.stderr + b.stderr)[-400:]))
    st["simple_rand"] = a
    da, db = open(a.json_path, "rb").read(), open(b.json_path, "rb").read()
    if da != db:
        oa, ob = json.load(open(a.json_path)), json.load(open(b.json_path))
        diff = [k for k in oa if oa[k] != ob.get(k)]
        raise AssertionError("0.json differs between runs; differing fields: %s" % diff)


def case_sketchy_end_to_end(S, st):
    base = st.get("simple_rand") or run_rt("simple_rand", S.nonce, BIG_FUEL, None, "sr-base")
    need(base.rc == 0, "simple_rand baseline failed: %d" % base.rc)
    qb = need_verified(base, "simple_rand baseline")
    r = run_rt("sketchy", S.nonce, 1_000_000_000_000, None, "sketchy", timeout=3000)
    need(r.rc == 0, "sketchy exit %d: %s" % (r.rc, r.stderr[-500:]))
    need(os.path.exists(r.json_path), "no output json")
    q = need_verified(r, "sketchy")
    need(q is not None and qb is not None, "quality not parsed (sketchy %s, simple_rand %s)" % (q, qb))
    print("  info: sketchy quality %s, simple_rand quality %s" % (q, qb))
    need(q > qb, "sketchy quality %d <= simple_rand quality %d" % (q, qb))


# combined_overrun_save_rejected: 20 GPU launches and cpu_steps derived from calibration runs
# (values recorded in the module docstring).
COMBINED_GPU_LAUNCHES = 20
COMBINED_FRACTION = 0.6


def sub_fuel(r, j):
    need(r.rc == 0, "calibration run exit %d: %s" % (r.rc, r.stderr[-400:]))
    f = r.lines[j]["fuel"]
    need(f is not None, "no fuel for sub-instance %d" % j)
    return f


def case_combined_overrun_save_rejected(S, st):
    j, kj = S.j, S.kj

    def hp(gl, cs):
        return {"mode": "cpu_gpu_overrun", "target_k": kj, "iters": GPU_ITERS,
                "gpu_launches": gl, "cpu_steps": cs}

    n0, m0 = COMBINED_GPU_LAUNCHES, 10_000_000
    fg = sub_fuel(run_rt("runtime_probe", S.nonce, BIG_FUEL, hp(n0, 0), "comb-cal-gpu"), j)
    fc = sub_fuel(run_rt("runtime_probe", S.nonce, BIG_FUEL, hp(0, m0), "comb-cal-cpu"), j)
    f0 = S.f0
    per_launch = (fg - f0) / n0
    per_step = (fc - f0) / m0
    need(per_launch > 0 and per_step > 0, "non-positive unit fuel: launch %s step %s" % (per_launch, per_step))
    gpu_part = n0 * per_launch
    cap = gpu_part / COMBINED_FRACTION
    steps = int(COMBINED_FRACTION * cap / per_step)
    fuel = math.ceil(cap * sum(S.ks) / kj)
    print("  info: per_launch=%.1f per_step=%.4f (cal fuel gpu=%d cpu=%d, f0=%d); gpu_launches=%d cpu_steps=%d "
          "--fuel %d target cap_j=%d" % (per_launch, per_step, fg, fc, f0, n0, steps, fuel, int(cap)))
    r = run_rt("runtime_probe", S.nonce, fuel, hp(n0, steps), "comb-run", timeout=CPU_RUN_TIMEOUT)
    need_ok_run(r, "cpu_gpu_overrun")
    need("unexpected gpu out-of-fuel" not in r.stderr, "GPU limit hit (gpu part too large): %s" % r.stderr[-300:])
    need("runtime_probe: cpu_gpu_overrun done" in r.stderr,
         "probe did not reach 'cpu_gpu_overrun done' (CPU exit 87 fired? cpu part too large): %s" % r.stderr[-300:])
    lj = r.lines[j]
    need(lj["exit"] == "0" and lj["complete"] and not lj["timed_out"],
         "sub-instance %d should be exit=0 complete timed_out=false: %s" % (j, lj))
    need(lj["fuel"] == lj["cap"] + 1, "sub-instance %d fuel %s != cap+1 (%d)" % (j, lj["fuel"], lj["cap"] + 1))
    sols = load_solutions(r)
    need(is_range(sols[j], kj, 0),
         "sub-instance %d is not solution A (0..%d); is B (1..=%d): %s" % (j, kj, kj, is_range(sols[j], kj, 1)))
    need_verified(r, "cpu_gpu_overrun")


CASES = [
    ("cpu_timeout_isolated", case_cpu_timeout_isolated),
    ("cpu_timeout_deterministic", case_cpu_timeout_deterministic),
    ("timeout_no_save_scores_zero", case_timeout_no_save_scores_zero),
    ("gpu_overlimit_save_rejected", case_gpu_overlimit_save_rejected),
    ("combined_overrun_save_rejected", case_combined_overrun_save_rejected),
    ("generation_not_charged", case_generation_not_charged),
    ("fuel_below_n", case_fuel_below_n),
    ("abort_fails_nonce", case_abort_fails_nonce),
    ("parent_killed_kills_child", case_parent_killed_kills_child),
    ("concurrent_nonces_same_output", case_concurrent_nonces_same_output),
    ("real_algorithm_deterministic", case_real_algorithm_deterministic),
    ("sketchy_end_to_end", case_sketchy_end_to_end),
]


def main():
    global RT, VF, LIBDIR, WORK
    if len(sys.argv) != 4:
        print(__doc__)
        return 2
    RT, VF, lib = [os.path.abspath(a) for a in sys.argv[1:4]]
    LIBDIR = os.path.join(lib, "cur_decomposition") if os.path.isdir(os.path.join(lib, "cur_decomposition")) else lib
    WORK = tempfile.mkdtemp(prefix="c009-accept-")
    failed = 0
    only = []
    try:
        try:
            S = find_setup()
            print("setup: nonce %d, k-list %s, j=%d (k_j=%d), f0_j=%s" % (S.nonce, S.ks, S.j, S.kj, S.f0))
        except Exception as e:  # noqa: BLE001
            print("FAIL setup: %s" % e)
            return 1
        st = {}
        only = [c for c in os.environ.get("CASES", "").split(",") if c]
        for name, fn in CASES:
            if only and name not in only:
                continue
            try:
                fn(S, st)
                print("PASS %s" % name)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print("FAIL %s: %s" % (name, e))
            sys.stdout.flush()
    finally:
        if os.environ.get("KEEP_WORK"):
            print("work dir kept: %s" % WORK)
        else:
            shutil.rmtree(WORK, ignore_errors=True)
    ran = len([c for c in CASES if not only or c[0] in only])
    print("%d/%d cases passed" % (ran - failed, ran))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
