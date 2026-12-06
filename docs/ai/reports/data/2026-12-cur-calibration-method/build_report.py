"""Builds the self-contained calibration report from summary.json + PNGs.

Usage: python build_report.py <outdir with summary.json and PNGs> <meta.json> <report.html>
"""
import json, sys, base64, math, html

OUT, META, DEST = sys.argv[1:4]
S = json.load(open(f"{OUT}/summary.json"))
M = json.load(open(META))
TRACKS = ["m=2000,n=3000,poly=false", "m=4000,n=4000,poly=false", "m=2000,n=2000,poly=true",
          "m=2000,n=3000,poly=true", "m=8000,n=8000,poly=true"]
ALGOS = ["sketchy", "simple_rand"]
MEAS = '<span class="m">MEASURED</span>'
EST = '<span class="e">ESTIMATE (unverified)</span>'


def img(name, alt):
    b = base64.b64encode(open(f"{OUT}/{name}.png", "rb").read()).decode()
    return f'<figure><img alt="{html.escape(alt)}" src="data:image/png;base64,{b}"><figcaption>{html.escape(alt)}</figcaption></figure>'


def sci(x, d=3):
    if x is None: return "n/a"
    if x == 0: return "0"
    e = int(math.floor(math.log10(abs(x))))
    if -2 <= e <= 4: return f"{x:,.{max(0, d - 1 - e) if e < d else 0}f}"
    return f"{x / 10 ** e:.{d - 1}f}e{e}"


def pct(x, d=1):
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def table(head, rows, cls=""):
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


MD = "docs/ai/reports/data/2026-12-cur-calibration-method"
DD = "docs/ai/reports/data/2026-12-cur-calibration"
REGEN = f"<code>python {MD}/analysis.py {DD}/t8-grid.jsonl {DD}/t8-ev-filtered.jsonl OUT</code>"
ov = S["overhead"]; fits = S["fits"]
for _e in S["gpu_time_split"].values():
    _e["unm_span"] = _e["unmetered_ms"] / _e["solve_span_ms"] if _e["solve_span_ms"] else None


def rng(a, key):
    v = [e[key] for k, e in S["gpu_time_split"].items() if k.endswith("|" + a) and e[key] is not None]
    return f"{100 * min(v):.0f}–{100 * max(v):.0f}%" if v else "n/a"


split = S["fuel_split"]; evs = S["gpu_time_split"]
qual = S["quality"]; bud = S["budget"]; cfit = S["c_fit"]; pq = S["proposal_quality"]
C = cfit["both"]["c"]
WNAME = f"k+{C} (fit, both)"
n_nonces = {k: len(v) for k, v in S["nonces"].items()}
nmin, nmax = min(n_nonces.values()), max(n_nonces.values())

# budget proposal
need_kc = max(v["need_w_kc_max"] for v in bud.values())
need_k = max(v["need_w_k_max"] for v in bud.values())
need_kc_cell = max(bud, key=lambda k: bud[k]["need_w_kc_max"])
BUDGET = M["budget_proposal"]
k8 = "m=8000,n=8000,poly=true|sketchy"
FUEL_RATE_8000 = bud[k8]["total_fuel_median"] / ov[k8]["solve"]["mean"]
sr_ov = [ov[f"{t}|simple_rand"]["overhead_share"] for t in TRACKS]
ctx_ratio = (sum(ov[f"{t}|sketchy"]["ctx"]["mean"] for t in TRACKS) / sum(ov[f"{t}|simple_rand"]["ctx"]["mean"] for t in TRACKS))
lost_sr = [split[f"{t}|simple_rand"]["lost_pending_fuel_over_charged"] for t in TRACKS]
lost_sk = [split[f"{t}|sketchy"]["lost_pending_fuel_over_charged"] for t in TRACKS]
pdiff = S["quality_paired_diff"]
nonpoly = [pdiff[t]["mean"] for t in TRACKS if "false" in t]
poly = [pdiff[t]["mean"] for t in TRACKS if "true" in t]
min_q_all = min(q["min"] for q in qual.values())
infl_k = fits["both"]["k"]["budget_inflation_max"]; infl_kc = fits["both"][WNAME]["budget_inflation_max"]

# final per-track proposals (floor of 3 nonces per bundle)
NBR = S["nb_rule"]
final_q = {t: dict(maq=pq[t]["min_active_quality"], nb=pq[t]["num_nonces_per_bundle"], rule_nb=pq[t]["num_nonces_per_bundle_rule"])
           for t in TRACKS if t in pq}
HO = S["c_holdout"]

_t8 = "m=8000,n=8000,poly=true"
fb_sd = qual[f"{_t8}|simple_rand"]["boot"][str(NBR["fallback"])]["sd"]
fb_margin = qual[f"{_t8}|simple_rand"]["median"] - pq[_t8]["min_active_quality"]
backend = {"challenges": {"c009": {
    "name": "cur_decomposition", "type": "gpu", "quality_type": "continuous",
    "max_fuel_budget": int(BUDGET),
    "active_tracks": {t: {"num_nonces_per_bundle": final_q[t]["nb"],
                          "min_active_quality": final_q[t]["maq"]} for t in TRACKS},
}}}

css = """
body{font-family:system-ui,-apple-system,Segoe UI,sans-serif;max-width:1100px;margin:2em auto;padding:0 1em;color:#222;line-height:1.45}
h1{font-size:1.6em}h2{margin-top:2em;border-bottom:1px solid #ccc;padding-bottom:.2em}h3{margin-top:1.4em}
table{display:block;overflow-x:auto;max-width:100%;border-collapse:collapse;margin:.8em 0;font-size:.85em}th,td{border:1px solid #ccc;padding:.25em .5em;text-align:right;vertical-align:top}
th{background:#f3f3f3}td:first-child,th:first-child{text-align:left}
table.claims td{text-align:left}
.m{background:#e3f4e3;color:#145214;padding:0 .3em;border-radius:3px;font-size:.8em;font-weight:600;white-space:nowrap}
.e{background:#fdf0d5;color:#7a4b00;padding:0 .3em;border-radius:3px;font-size:.8em;font-weight:600;white-space:nowrap}
.s{background:#e6eefb;color:#1a3d7a;padding:0 .3em;border-radius:3px;font-size:.8em;font-weight:600;white-space:nowrap}
code,pre{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:.85em}pre{background:#f6f6f6;padding:.6em;overflow-x:auto}
figure{margin:1em 0}figure img{max-width:100%;border:1px solid #eee}figcaption{font-size:.85em;color:#555}
.box{border-left:4px solid #888;background:#fafafa;padding:.5em 1em;margin:1em 0}
"""

P = []
P.append(f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>c009 CUR calibration: fuel weights, budget, quality</title>
<style>{css}</style></head><body>
<h1>c009 (CUR decomposition) sub-instance calibration</h1>
<p>Branch <code>cur-challenge</code> at <code>{M['head']}</code>. Measured on {M['box']} inside the c009 dev image
(<code>{M['image']}</code>), {M['date']}. Algorithms: <code>sketchy</code> (block-Krylov + max-volume baseline, default hyperparameters)
and <code>simple_rand</code> (uniform random rows/columns, 5 trials). rand_hash <code>accept</code>.
Fuel budget <code>--fuel {M['fuel']}</code> for every run, so that no sub-instance times out.</p>
<p>Labels: {MEAS} = produced by a command run on this branch in this session (command or file named);
{EST} = a judgment, extrapolation or derivation that was not run. Facts read from source are {MEAS} only where the
<code>grep</code>/<code>sed</code> command that shows them is given.
Timings are for a Tesla T4 only. Fuel counts are instruction counts, so for these two algorithms they should not depend on the GPU model
{EST} (not tested here; c006 showed fuel can depend on SM count for algorithms whose work depends on it).</p>
""")

# ---------------- claim table ----------------
claims = []
def claim(c, v, lab, src):
    claims.append([c, v, lab, src, M["date"]])
claim("Valid runs / discarded runs (fuel grid)", f"{S['n_runs_valid']} / {S['n_runs_discarded']}", MEAS, "<code>docs/ai/reports/data/2026-12-cur-calibration/t8-grid.jsonl</code> via <code>python docs/ai/reports/data/2026-12-cur-calibration-method/analysis.py docs/ai/reports/data/2026-12-cur-calibration/t8-grid.jsonl docs/ai/reports/data/2026-12-cur-calibration/t8-ev-filtered.jsonl OUT</code>")
claim("Nonces per (track, algorithm) cell", f"{nmin}" + ("" if nmin == nmax else f"-{nmax}"), MEAS, "same")
claim("Valid / discarded CUDA-event runs", f"{S['n_ev_valid']} / {S['n_ev_discarded']}", MEAS, "<code>docs/ai/reports/data/2026-12-cur-calibration/t8-ev-filtered.jsonl</code> via <code>analysis.py</code>")
claim("CUDA-event runs whose verifier quality equals the clean run's (same track, algorithm, nonce)", S["ev_quality_matches_grid"], MEAS, "<code>analysis.py</code>")
claim("Largest fuel_i / cap_i in any valid run", f"{S['max_fuel_over_cap']:.4f}", MEAS, "parent stderr lines")
claim("Caps equal split_fuel(budget, target_k) in every run (w = target_k in the measured build)", str(S["caps_equal_split_of_target_k"]), MEAS, "<code>analysis.py</code> recomputation")
claim("Patched runtime gives a byte-identical 0.json to the clean runtime (sketchy, m=2000,n=2000,poly=true, nonce 0)", M["det_check"], MEAS, "<code>docs/ai/reports/data/2026-12-cur-calibration-method/t8-grid.log.txt</code> (sha256 lines of both outputs)")
for t in TRACKS:
    o = ov.get(f"{t}|sketchy")
    if o: claim(f"sketchy overhead per child, {t}", f"{o['overhead_per_child_s']:.2f} s ({pct(o['overhead_share'],0)} of wall)", MEAS, "T8CHILD/T8PARENT lines + script wall clock")
claim("Best c in w = k + c (worst-case inflation, both algorithms)", f"{C} (inflation {infl_kc:.3f})", MEAS, "grid search c = 0..1000 in <code>analysis.py</code>")
claim("Worst-case inflation with w = k (both algorithms)", f"{infl_k:.3f}", MEAS, "<code>analysis.py</code>")
for _n, _h in HO.items():
    claim(f"Held-out check of c ({_n})", f"fitted c = {_h['c']}; held-out worst inflation {_h['test_inflation']:.3f} (w = k: {_h['test_inflation_w_k']:.3f})", MEAS, "<code>analysis.py</code> (<code>c_holdout</code>)")
for a in ALGOS:
    f = fits[a]
    claim(f"Pearson r(fuel, k·m·n) pooled over tracks, {a}", f"{f['k·m·n']['r_pooled']:.3f}", MEAS, "<code>analysis.py</code>")
for t in TRACKS:
    for a in ALGOS:
        e = evs.get(f"{t}|{a}")
        if e: claim(f"Unmetered share of bracketed GPU time, {a}, {t}", pct(e["unmetered_share"]), MEAS, "<code>docs/ai/reports/data/2026-12-cur-calibration-method/t8-ev.patch</code>, data <code>docs/ai/reports/data/2026-12-cur-calibration/t8-ev-filtered.jsonl</code>")
for a in ALGOS:
    v = [split[f"{t}|{a}"]["lost_pending_fuel_over_charged"] for t in TRACKS if f"{t}|{a}" in split]
    claim(f"cuBLAS fuel left pending in the .so (never charged) / charged fuel, {a}", f"{pct(min(v))} to {pct(max(v))}", MEAS, "T8CHILD <code>so_pending_raw</code>/20")
for t in TRACKS:
    for a in ALGOS:
        q = qual.get(f"{t}|{a}")
        if q: claim(f"Quality min / median / max, {a}, {t}", f"{q['min']} / {q['median']:.0f} / {q['max']}", MEAS, "verifier <code>quality:</code> lines")
claim("Largest budget any run needed with w = k + c", sci(need_kc), MEAS, need_kc_cell)
claim("max_fuel_budget proposal", f"{BUDGET:.0e}", EST, "judgment: headroom over the measured need")
claim("sketchy fuel rate on the 8000² track (median total fuel / mean Σ solve time)", f"{sci(FUEL_RATE_8000)} fuel/s", MEAS, "<code>analysis.py</code> (<code>budget</code>, <code>overhead</code>)")
claim("min_active_quality, num_nonces_per_bundle proposals", "section 6", EST, "rules applied to measured distributions")
claim("Sgemm adds 5·m·n·k to cudarc's host counter (m·n·k/4 fuel after /20); other cuBLAS calls add 5 (0.25 fuel); cuSOLVER adds nothing", "-", MEAS, "in cudarc 325f9f5 <code>src/</code>: <code>sed -n 166,168p lib.rs</code> (<code>fetch_add(amount * 5)</code>); <code>grep -n 'add_fuel_used(' cublas/sys/mod.rs | grep -v 'add_fuel_used(1)'</code> → only line 16253, <code>m*n*k</code>; <code>grep -rn add_fuel_used cusolver | wc -l</code> → 0")
claim("Regenerate summary.json and this HTML from committed files", "-", MEAS, f"{REGEN}; then <code>python {MD}/build_report.py OUT {MD}/meta.json OUT/report.html</code> (numpy 2.5.5, matplotlib 3.11.2)")
claim("Spec estimate of 0.3-0.5 s per child", "superseded by the overhead rows above", EST, "spec §7 (never measured)")
P.append("<h2>1. Claim table</h2>" + table(["claim", "value", "label", "command or file", "when"], claims, "claims"))
P.append(f"""<h2>Summary of the proposal</h2>
<div class="box"><b>Proposal (needs owner approval; no code was changed):</b>
<ul>
<li>Fuel weight <code>w_i = target_k_i + {C}</code> instead of <code>w_i = target_k_i</code>. Worst-case budget inflation over
all measured nonces, both algorithms: {infl_k:.2f}x with <code>w = k</code>, {infl_kc:.2f}x with <code>w = k + {C}</code> {MEAS}.
The value {C} is fitted to two algorithms; whether it suits other solvers is an {EST}.</li>
<li><code>max_fuel_budget = {BUDGET:.0e}</code> ({EST}: {BUDGET / need_kc:.1f}x the largest budget any measured run needed, {sci(need_kc)} for {need_kc_cell}).</li>
<li>Per-track <code>min_active_quality</code> and <code>num_nonces_per_bundle</code>: see section 6 ({EST}, derived from measured distributions).</li>
</ul></div>
""")

# ---------------- method ----------------
P.append(f"""<h2>2. Method</h2>
<ul>
<li>Box: {M['box']}. HEAD synced with <code>sync-tig-gpu.sh</code> ({M['head']}). Clean builds:
<code>build_algorithm simple_rand</code>, <code>build_algorithm sketchy</code>,
<code>cargo build -r -p tig-runtime -p tig-verifier --features c009</code> (box log, not kept).
sha256: sketchy.so <code>{M['sha']['sketchy.so'][:16]}…</code>, simple_rand.so <code>{M['sha']['simple_rand.so'][:16]}…</code>,
clean tig-runtime <code>{M['sha']['rt_clean'][:16]}…</code>.</li>
<li>Patch 1 (<code>t8-rt.patch</code>; applied on the box only, never to the committed code tree; sha256 <code>{M['sha']['rt_patch'][:16]}…</code>): <code>eprintln!</code> lines in the runtime
parent (wall time per child) and child (context+PTX load, generation, solve, final-record times; CPU fuel
<code>cap − __fuel_remaining</code> and GPU fuel <code>gbl_FUELUSAGE/20</code> at the final record; the value of the algorithm library's own
<code>__cudarc_fuel_used</code> after <code>entry_point</code> returns), and one line in <code>generate_sub_instances</code> printing
<code>true_rank</code> and <code>target_k</code>. The runtime is not instrumented, so these lines do not change fuel: the patched runtime's
<code>0.json</code> was byte-identical to the clean runtime's on a check run ({M['det_check']}). Per-sub-instance <code>fuel_i</code> comes from the
parent's existing <code>sub-instance i: …</code> stderr lines, as the audit requires.</li>
<li>Grid: 5 tracks x nonces {M['nonce_desc']} x 2 algorithms, script <code>docs/ai/reports/data/2026-12-cur-calibration-method/grid.sh</code>, job commands
<code>docs/ai/reports/data/2026-12-cur-calibration-method/job1.txt</code> and <code>job2.txt</code>, logs <code>docs/ai/reports/data/2026-12-cur-calibration-method/t8-grid.log.txt</code> and <code>t8-ev2.log.txt</code>,
raw records <code>docs/ai/reports/data/2026-12-cur-calibration/t8-grid.jsonl</code> (one JSON line per run: all runtime stderr lines,
wall time, <code>0.json</code> fuel and hash, verifier output).</li>
<li>Discard rule (audit): a run counts only if the runtime exits 0, there are 8 <code>sub-instance</code> lines, every line shows
<code>timed_out=false</code> and <code>fuel &lt; cap</code>, and the verifier prints a quality. Discarded: <b>{S['n_runs_discarded']}</b> of
{S['n_runs_valid'] + S['n_runs_discarded']}. Cross-checks: parent fuel equals the child's own consumed value in every sub-instance
({S['child_consumed_matches_parent']}); <code>0.json</code> <code>fuel_consumed</code> equals Σ min(fuel_i, cap_i+1) in every run
({S['fuel_sum_matches_output']}); CPU + GPU fuel equals fuel_i everywhere ({all(v['cpu_plus_gpu_equals_fuel'] for v in split.values())}).</li>
<li>Patch 2 (<code>t8-ev.patch</code>; applied on the box only, never to the committed code tree; sha256 <code>{M['sha']['ev_patch'][:16]}…</code>): CUDA events around every library call in
<code>sketchy</code> and <code>simple_rand</code> and inside the challenge's <code>evaluate_fast_fnorm</code> path (compiled into each
<code>.so</code>). Each call is bracketed by two events on the solver stream and the elapsed GPU time is summed per category. This patch
changes the algorithms' CPU code (so their CPU fuel), which is why it ran separately ({S['n_ev_valid']} runs, nonces {M['ev_nonces']})
and its fuel is not used. Its verifier qualities equal the clean runs' in {S['ev_quality_matches_grid']} runs.</li>
<li>Data in the repo, <code>docs/ai/reports/data/2026-12-cur-calibration/</code>: <code>t8-grid.jsonl</code> is the raw grid file
(sha256 <code>e5c301ca…</code>, identical on the box and locally after a tar stream). <code>t8-ev-filtered.jsonl</code> is the CUDA-event file
(raw sha256 <code>2928615f…</code>) with only the <code>T8EV</code> and <code>sub-instance</code> stderr lines kept, to stay under 1 MB; the
analysis gives an identical summary from either. Patches, scripts and logs are committed in <code>docs/ai/reports/data/2026-12-cur-calibration-method/</code>
(<code>t8-rt.patch</code>, <code>t8-ev.patch</code>, <code>mkev.py</code> which generated the event patch, <code>grid.sh</code>,
<code>job1.txt</code>, <code>job2.txt</code>, <code>analysis.py</code>, <code>build_report.py</code>, <code>meta.json</code>). The patches were
never applied to the committed tree. Regenerate with <code>python docs/ai/reports/data/2026-12-cur-calibration-method/analysis.py docs/ai/reports/data/2026-12-cur-calibration/t8-grid.jsonl docs/ai/reports/data/2026-12-cur-calibration/t8-ev-filtered.jsonl OUT</code> and <code>python docs/ai/reports/data/2026-12-cur-calibration-method/build_report.py OUT docs/ai/reports/data/2026-12-cur-calibration-method/meta.json OUT/report.html</code>.</li>
<li>Both patches were reverted on the box with <code>git checkout --</code>; the clean <code>.so</code>/<code>.ptx</code> files were copied back
(sha256 unchanged).</li>
</ul>""")


MD = "docs/ai/reports/data/2026-12-cur-calibration-method"
fields = [
 ["T8PARENT", "child_wall_us", f"Parent, <code>{MD}/t8-rt.patch</code>. Starts just before <code>cmd.status()</code> (fork, exec and wait for child i); stops when it returns."],
 ["T8PARENT", "loop_us", "Parent. Starts before the loop over children; stops after <code>0.json</code> is written. Recorded, not used in the report."],
 ["T8META", "true_rank, target_k", "Printed in <code>generate_sub_instances</code> for each generated index, from <code>sample_design_metadata</code>."],
 ["T8CHILD", "ctx_us", "Child. Starts before <code>Ptx::from_src</code> (after the PTX file is read and the fuel limit substituted); covers <code>CudaContext::new</code>, <code>set_blocking_synchronize</code>, <code>load_module</code>, stream handles and <code>get_device_prop</code>; stops just before <code>generate_sub_instances</code>."],
 ["T8CHILD", "gen_us", "Child. <code>generate_sub_instances(&[i])</code>, <code>gen_stream.synchronize()</code> and the reset of the runtime's <code>__cudarc_fuel_used</code>; stops before <code>initialize_kernel</code> is loaded."],
 ["T8CHILD", "solve_us", "Child. The <code>catch_unwind</code> call of <code>entry_point</code>, including every <code>save_solution</code> (each runs <code>finalize</code> and writes a record)."],
 ["T8CHILD", "final_us", "Child. The last <code>finalize()</code> and the write of the complete record."],
 ["T8CHILD", "cpu_fuel", "<code>cap − __fuel_remaining</code> at the last <code>finalize()</code>."],
 ["T8CHILD", "gpu_fuel", "<code>finalize_kernel</code>'s fuel usage / 20 at the last <code>finalize()</code> (includes the runtime's pending cuBLAS fuel, which was 0)."],
 ["T8CHILD", "rt_pending_raw", "The runtime's <code>__cudarc_fuel_used</code> swapped out in the last <code>finalize()</code>, raw units (5 per unit of <code>add_fuel_used</code>; /20 gives fuel)."],
 ["T8CHILD", "so_pending_raw", "The algorithm library's own <code>__cudarc_fuel_used</code> (via <code>library.get</code>), read after <code>entry_point</code> returns and before the last <code>finalize()</code>; raw units, /20 gives fuel."],
 ["T8CHILD", "errorstat, consumed, target_k", "GPU error status and <code>cpu_fuel + gpu_fuel</code> from the last <code>finalize()</code>; the sub-instance's <code>target_k</code>."],
 ["derived", "process / child", "<code>child_wall_us − ctx_us − gen_us − solve_us − final_us</code>: process start, argument and settings parsing, <code>dlopen</code>, PTX file read, context teardown, exit."],
 ["T8EV", "wall_ms", f"Algorithm library, <code>{MD}/t8-ev.patch</code> (generated by <code>mkev.py</code>). Host time of the wrapped <code>solve_challenge</code>."],
 ["T8EV", "&lt;category&gt;: [ms, calls]", "Summed GPU time between two CUDA events (timing enabled) recorded on the solver stream immediately before and after each call; the end event is synchronised, so each bracket waits for its call. Categories: <code>sgemm</code> (algorithm <code>cublas.gemm</code>), <code>alg_kernel</code> (launches of <code>standard_gaussian_kernel</code>, including cudarc's fuel check after each launch), <code>cusolver</code> (every <code>cusolverDn*</code> call), <code>other_cublas</code> (<code>cublasSgeam</code>), <code>challenge_kernel</code> (challenge kernels launched by the algorithm or by <code>evaluate_fast_fnorm</code>), <code>sgemm_challenge</code>, <code>other_cublas_challenge</code> (Strsm, Snrm2, Saxpy) and <code>cusolver_challenge_thin_qr</code> (<code>thin_qr_with_r</code>) inside <code>evaluate_fast_fnorm</code>."],
 ["T8EV", "total_solve, total_evaluate_fast_fnorm", "Wrapper brackets around the whole inner solve and around each <code>evaluate_fast_fnorm</code> call. They contain the leaf brackets and are not added to the sums."],
]
P.append("<h3>Field definitions</h3>" + table(["line", "field", "start and stop, or source"], fields, "claims"))

# ---------------- overhead ----------------
rows = []
for a in ALGOS:
    for t in TRACKS:
        o = ov.get(f"{t}|{a}")
        if not o: continue
        rows.append([a, t, o["n"], f"{o['wall']['mean']:.2f}", f"{o['solve']['mean']:.2f}", f"{o['overhead']['mean']:.2f}",
                     pct(o["overhead_share"], 0), f"{o['overhead_per_child_s']:.3f}",
                     f"{o['ctx']['mean'] / 8:.3f}", f"{o['gen']['mean'] / 8:.3f}", f"{o['child_other']['mean'] / 8:.3f}",
                     f"{o['final']['mean'] / 8 * 1000:.1f} ms", f"{o['parent']['mean']:.3f}"])
P.append(f"""<h2>3. Per-child overhead (Step 1) {MEAS}</h2>
<p>Overhead = parent wall time (script clock around <code>tig-runtime</code>) minus the sum of the eight children's
<code>entry_point</code> times. Means over the nonces in each cell. The per-child columns split it: context creation + PTX load +
device query; generation (both shared bases are rebuilt in every child, then one sub-instance is extracted); process start,
<code>dlopen</code> and exit (child wall time minus everything timed inside the child); writing the final record. The last column is
time in the parent outside the children.</p>""" +
table(["algorithm", "track", "runs", "wall s", "Σ solve s", "overhead s", "overhead share", "overhead / child s",
       "ctx+PTX / child s", "generation / child s", "process / child s", "final record / child", "parent-only s"], rows) +
img("overhead", "Mean wall time per sub-instance child, split by phase (seconds), both algorithms") +
f"""<p>The spec's unverified estimate of 0.3–0.5 s per child is low. Measured overhead per child is
{min(ov[f'{t}|sketchy']['overhead_per_child_s'] for t in TRACKS):.2f}–{max(ov[f'{t}|sketchy']['overhead_per_child_s'] for t in TRACKS):.2f} s
for <code>sketchy</code>. On the 8000² track most of it is generation (both 8000×8000 bases are rebuilt in each of the 8 children).
Context + PTX load takes {ctx_ratio:.1f}x as long for <code>sketchy</code> as for <code>simple_rand</code>; I did not investigate why.
For <code>simple_rand</code>, which solves in tens of milliseconds per sub-instance, overhead is {pct(min(sr_ov),0)}–{pct(max(sr_ov),0)} of wall time.</p>""")

# ---------------- fuel vs weights ----------------
def fit_rows(a):
    r = []
    for name, v in fits[a].items():
        r.append([name, f"{v['r_pooled']:.3f}", f"{v['r_within_track_min']:.3f}", f"{v['ratio_maxmin']:.2f}", f"{v['ratio_cv']:.3f}",
                  f"{v['share_ratio_min']:.3f}", f"{v['share_ratio_max']:.3f}", f"{v['share_ratio_cv']:.3f}",
                  f"{v['budget_inflation_median']:.3f}", f"{v['budget_inflation_max']:.3f}",
                  ", ".join(f"{x:+.2f}" for x in v["intercept_share_within_track"])])
    return r
head = ["weight w", "r(fuel,w) pooled", "r within track (min)", "fuel/w max/min", "fuel/w CV", "share ratio min", "share ratio max",
        "share ratio CV", "inflation median", "inflation max", "intercept share per track"]
P.append(f"""<h2>4. Fuel per sub-instance and the weight formula (Step 2) {MEAS}</h2>
<p>{S['n_subinstance_rows']} sub-instance records (track, nonce, sub-instance, true_rank, target_k, fuel). Columns:</p>
<ul>
<li><b>r(fuel, w)</b>: Pearson correlation, pooled over all tracks and within each track (minimum over tracks shown).</li>
<li><b>fuel/w</b>: spread of fuel_i / w_i over all sub-instances (max/min and coefficient of variation), as the audit asks. Pooled over
tracks, so factors of m and n matter here.</li>
<li><b>share ratio</b>: per nonce, (fuel_i / Σ fuel) / (w_i / Σ w). This is what the cap split depends on, because all eight caps
come from one budget and share m and n. 1 means the sub-instance gets exactly the share of the budget it uses. Weights that differ only by
a factor of m and n (<code>k</code>, <code>k(m+n)</code>, <code>k·m·n</code>) give identical share ratios.</li>
<li><b>inflation</b>: per nonce, max share ratio = the budget needed so that no sub-instance times out, divided by the fuel actually
used. Median and worst over nonces.</li>
<li><b>intercept share</b>: fit fuel = a + b·w within each track; a / (a + b·median w). A large value means a proportional split
mis-allocates even when r is high.</li>
</ul>
<h3>sketchy</h3>{table(head, fit_rows('sketchy'))}
<h3>simple_rand</h3>{table(head, fit_rows('simple_rand'))}
<h3>both algorithms pooled</h3>{table(head, fit_rows('both'))}
""" + img("fuel_vs_k", "Fuel per sub-instance against target_k, log-log, coloured by track") +
img("fuel_per_mn_vs_k", "Fuel per sub-instance divided by m·n, against target_k") +
img("share_ratio", "Within-nonce share ratio (fuel share / cap share) for three weights; whiskers are min and max") +
img("inflation_vs_c", "Budget inflation (budget needed for no timeouts / fuel used) for w = target_k + c, worst and median nonce. The sketchy worst-nonce line lies under the both-algorithms line") +
f"""<h3>Reading</h3>
<ul>
<li><code>simple_rand</code>'s fuel is almost exactly proportional to k·m·n (pooled r = {fits['simple_rand']['k·m·n']['r_pooled']:.4f},
fuel/(k·m·n) max/min {fits['simple_rand']['k·m·n']['ratio_maxmin']:.2f}). Its fuel is dominated by the metered Sgemm calls in
<code>evaluate_fast_fnorm</code>, which cudarc charges m·n·k/4 each (claim table). With <code>w = k</code> its worst nonce needs
{fits['simple_rand']['k']['budget_inflation_max']:.3f}x its fuel.</li>
<li><code>sketchy</code>'s fuel per unit k falls with matrix size and is higher, relative to k, for small k. With <code>w = k</code> its worst
nonce needs {fits['sketchy']['k']['budget_inflation_max']:.2f}x its fuel, because the smallest-k sub-instances get too small a share. Adding a
constant to k fixes most of this: the worst case is lowest at c = {cfit['sketchy']['c']} for sketchy alone
({cfit['sketchy']['inflation']:.3f}x) and c = {C} for both algorithms ({infl_kc:.3f}x). Per-track best c for sketchy:
{', '.join(f"{t.split(',poly')[0]}{' poly' if 'true' in t else ''}: {S['c_fit_per_track'][f'{t}|sketchy']['c']}" for t in TRACKS)}.</li>
<li>Held-out check {MEAS}: fitting c on nonces 0–12 (both algorithms) gives c = {HO['fit 0-12, test 13-24']['c']}, and its worst inflation on
nonces 13–24 is {HO['fit 0-12, test 13-24']['test_inflation']:.3f} (w = k there: {HO['fit 0-12, test 13-24']['test_inflation_w_k']:.3f}). Fitting on even
nonces gives c = {HO['fit even, test odd']['c']} and {HO['fit even, test odd']['test_inflation']:.3f} on odd nonces. So c is not overfitted to these
nonces; whether it suits other solvers is still open.</li>
<li><code>k²</code> and <code>k²(m+n)</code> correlate well but mis-allocate badly (share ratios up to {fits['both']['k^2']['share_ratio_max']:.0f}x):
fuel is close to linear in k, not quadratic.</li>
<li>The m and n factors do not change the split inside a nonce. They matter only for the budget across tracks (section 7).</li>
</ul>""")

# ---------------- unmetered ----------------
rows = []
for a in ALGOS:
    for t in TRACKS:
        s = split.get(f"{t}|{a}")
        if not s: continue
        rows.append([a, t, pct(s["cpu_share"], 2), pct(s["gpu_share"], 2), pct(s["lost_pending_fuel_over_charged"], 2),
                     pct(s["lost_pending_max_per_sub"], 2), s["rt_pending_nonzero"]])
fs_table = table(["algorithm", "track", "CPU fuel share", "GPU fuel share", "pending .so cuBLAS fuel lost / charged", "worst sub-instance", "runtime pending ≠ 0"], rows)
rows = []
CATS = ["sgemm", "sgemm_challenge", "alg_kernel", "cusolver", "other_cublas", "other_cublas_challenge", "cusolver_challenge_thin_qr", "challenge_kernel"]
for a in ALGOS:
    for t in TRACKS:
        e = evs.get(f"{t}|{a}")
        if not e: continue
        tot = e["metered_ms"] + e["unmetered_ms"]
        rows.append([a, t, e["n"], f"{e['metered_ms'] / e['n']:.0f}", f"{e['unmetered_ms'] / e['n']:.0f}", f"<b>{pct(e['unmetered_share'])}</b>",
                     pct(e["unmetered_ms"] / e["solve_span_ms"]) if e["solve_span_ms"] else "n/a",
                     pct(e["bracketed_share_of_span"])] + [pct(e["by_cat_ms"][c] / tot if tot else None, 0) for c in CATS])
ev_table = table(["algorithm", "track", "runs", "metered ms/run", "unmetered ms/run", "unmetered share of bracketed GPU time",
                  "unmetered / solve span", "bracketed / solve span"] + CATS, rows)
P.append(f"""<h2>5. Unmetered work (Step 2b)</h2>
<h3>5.1 What is charged</h3>
<ul>
<li>Instrumented algorithm kernels (here only <code>standard_gaussian_kernel</code> in sketchy) charge per basic block on the GPU {MEAS}:
<code>grep -n "block_fuel = sum\\|atom.global.add.u64" tig-binary/scripts/build_ptx</code> shows the per-block sum (line 210) and the atomic
adds to the fuel counter (lines 225, 231).</li>
<li><code>cublasSgemm_v2</code> adds 5·m·n·k to cudarc's host-side counter, which becomes m·n·k/4 fuel after the /20 scale. Every other
cuBLAS call adds 5 (0.25 fuel). cuSOLVER adds nothing {MEAS} (commands in the claim table).</li>
<li>Challenge kernels (<code>extract_rows_kernel</code>, <code>extract_columns_kernel</code>, the fast-U kernels, …) are excluded from
instrumentation by <code>build_ptx</code> {MEAS}: <code>grep -n "kernels_to_ignore = " tig-binary/scripts/build_ptx</code> (line 278) builds the
ignore list from every kernel in the framework and challenge <code>.cu</code> files, before the algorithm's files are appended.
<code>sketchy</code> calls <code>extract_rows_kernel</code> directly, so that work is unmetered too.</li>
<li>CPU fuel is committed to <code>__fuel_remaining</code> only when an instrumented function returns {EST} (from reading tig-foundation/llvm
FuelRTSig.cpp during implementation; not re-checked in this task).</li>
<li>The algorithm library has its own copy of <code>__cudarc_fuel_used</code> (tig-runtime does not export one; the <code>.so</code>
exports it: <code>nm -D sketchy.so</code> shows <code>B __cudarc_fuel_used</code> {MEAS}). That counter moves into the GPU fuel counter only
at the next checked kernel launch on the fuel-check stream (cudarc <code>perform_fuel_check</code>, <code>launch.rs:321</code>). Whatever is
still pending when the solver returns is never charged (measured size in 5.2); the single path has the same gap {EST} (not run here).</li>
</ul>
<h3>5.2 CPU/GPU fuel split and lost pending fuel {MEAS}</h3>
<p>From the child's final record. "Pending .so cuBLAS fuel lost" is the algorithm library's <code>__cudarc_fuel_used</code> after
<code>entry_point</code> returned, divided by 20, relative to the fuel that was charged. The runtime's own counter was 0 in every
sub-instance (last column).</p>{fs_table}
<p><code>simple_rand</code> loses {pct(min(lost_sr),3)}–{pct(max(lost_sr),3)} of its charged fuel (1/9 = 11.111%): the Sgemm calls of its
last <code>evaluate_fast_fnorm</code> come after its last kernel launch and are never transferred (cause inferred from the code path, not
traced) {EST}. <code>sketchy</code> loses {pct(min(lost_sk))}–{pct(max(lost_sk))}. The same pending amount is also missing
when <code>save_solution</code> checks a save against the cap, so a save can be accepted with up to that much uncharged work.</p>
<h3>5.3 GPU time in metered and unmetered calls {MEAS}</h3>
<p>CUDA-event patch, nonces {M['ev_nonces']}. "Metered" = <code>sgemm</code> (algorithm Sgemm), <code>sgemm_challenge</code> (Sgemm inside
<code>evaluate_fast_fnorm</code>, charged because it runs in the <code>.so</code>), <code>alg_kernel</code> (instrumented algorithm kernels,
including the fuel-check <code>finalize_kernel</code> launch and copy cudarc does after each launch). "Unmetered" = cuSOLVER, other cuBLAS
calls (flat 0.25 fuel each), the challenge's thin QR (cuSOLVER + a challenge kernel), and challenge kernels. "Solve span" is GPU time between
events at the start and end of <code>solve_challenge</code>; the part not bracketed is host work (CPU fuel), memory copies and idle gaps.
Each bracket synchronises, so the patched runs are slower than clean runs; the bracketed times themselves are GPU times.</p>
{ev_table}""" + (img("gpu_time_split", "Share of bracketed GPU time per call category; hatched bars are unmetered") if evs else "") +
f"""<p><b>How far fuel caps limit CUR solvers.</b> For <code>sketchy</code>, {rng('sketchy','unmetered_share')} of its bracketed GPU time is in
calls that cost no size-dependent fuel (cuSOLVER QR and SVD dominate), but bracketed GPU time is only {rng('sketchy','bracketed_share_of_span')}
of its solve span; the rest (host work, memory copies, idle gaps) was not broken down. Unmetered GPU time is {rng('sketchy','unm_span')} of
<code>sketchy</code>'s solve span and {rng('simple_rand','unm_span')} of <code>simple_rand</code>'s (the challenge's thin QR inside
<code>evaluate_fast_fnorm</code> is the largest part). A solver that moves work into cuSOLVER (QR, SVD, eigendecompositions) can spend GPU time that the
cap does not bound. The cap does bound CPU work, Sgemm and the solver's own kernels. A budget therefore bounds wall time only for solvers that
look like these two; this is a known limit of the current cudarc metering, not of the sub-instance design.</p>""")

# ---------------- quality ----------------
rows = []
for t in TRACKS:
    for a in ALGOS:
        q = qual.get(f"{t}|{a}")
        if not q: continue
        rows.append([t, a, q["n"], q["min"], f"{q['median']:.0f}", q["max"], f"{q['sd']:.0f}"] +
                    [f"{q['boot'][str(N)]['sd']:.0f}" for N in [3, 5, 9, 15, 25]])
q_table = table(["track", "algorithm", "nonces", "min", "median", "max", "SD", "bundle-median SD, N=3", "N=5", "N=9", "N=15", "N=25"], rows)
rows = []
for t in TRACKS:
    d = S["quality_paired_diff"].get(t)
    if d: rows.append([t, d["n"], f"{d['mean']:.0f}", d["min"], d["max"], f"{d['sketchy_better']}/{d['n']}"])
pd_table = table(["track", "paired nonces", "mean sketchy − simple_rand", "min", "max", "sketchy better"], rows)
rows = []
for t in TRACKS:
    p = pq.get(t); f = final_q.get(t)
    if not p: continue
    rn = p["num_nonces_per_bundle_rule"]
    rows.append([t, f"{p['gap']:.0f}", f"{p['gap'] / 4:.0f}", f"{p['sd_nonce']:.0f}",
                 (f"{p['sd_before'][0]}: {p['sd_before'][1]:.0f}" if p["sd_before"] else "–"),
                 (f"{rn}: {p['sd_at_choice']:.0f}" if rn else f"none (SD at {NBR['cap']}: {p['sd_at_cap']:.0f})"),
                 f"<b>{f['nb']}</b>" + ("" if rn else " (fallback)"), f"<b>{f['maq']}</b>",
                 f"{bud[f'{t}|sketchy']['wall_s_median']:.1f}"])
prop_table = table(["track", "quality gap (paired mean)", "gap/4", "max per-nonce SD", "largest odd N failing the rule: SD",
                    f"smallest odd N in 3..{NBR['cap']} with SD ≤ gap/4: SD", "proposed num_nonces_per_bundle",
                    "proposed min_active_quality", "sketchy wall s / nonce (T4, median)"], rows)
P.append(f"""<h2>6. Quality distributions (Step 2c) {MEAS}, and bundle proposals {EST}</h2>
<p>Verifier <code>quality:</code> for every nonce of the fuel grid (rounded mean of the 8 sub-instance scores ×10⁶). Bundle-median SD is a
bootstrap (20 000 resamples of N nonces drawn with replacement from the measured qualities; numpy generator seeded with
<code>[12345, track index, algorithm index, N]</code>, so each N has its own stream). It is computed for every odd N from 1 to {NBR['cap']}.</p>
{q_table}""" + img("quality_hist", "Verifier quality per nonce, per track, both algorithms") + f"""
<h3>Paired difference (same nonce)</h3>{pd_table}
<p>On the two non-poly tracks the strong baseline beats random sampling by a mean of {min(nonpoly):.0f}–{max(nonpoly):.0f} quality units
(of 1 000 000). On the poly tracks the mean gap is {min(poly):.0f}–{max(poly):.0f}, and on the 8000² track it is smaller than the nonce-to-nonce SD: the polynomial-spectrum instances barely
separate a good solver from random sampling at these k. This is a property of the challenge's scoring and instance design, which Task 8 does not
change, but it limits what any bundle size can resolve on those tracks.</p>
<h3>Proposed values {EST}</h3>
<p>Rules (judgments): <code>min_active_quality</code> = the lowest measured <code>simple_rand</code> nonce quality on the track, rounded down to
a multiple of 10 000, so that a solver at least as good as uniform random sampling has active bundles and a broken solver does not.
<code>num_nonces_per_bundle</code> = the smallest odd N, searched over every odd N from 3 to a cap of {NBR['cap']}, whose bootstrap bundle-median
SD (the larger of the two algorithms') is at most a quarter of the paired sketchy − simple_rand gap. Starting at 3 means one outlying nonce
cannot set a bundle's median. Fallback: where no odd N up to the cap meets the rule, use {NBR['fallback']}. It applies only to the 8000² track:
there sketchy beats simple_rand on only {pdiff[_t8]['sketchy_better']} of {pdiff[_t8]['n']} nonces, gap/4 is {pq[_t8]['gap'] / 4:.0f}, and even at N = {NBR['cap']}
the SD is {pq[_t8]['sd_at_cap']:.0f}, so no bundle size in range resolves the gap and the bundle only has to keep the active check stable.
With {NBR['fallback']}, the bootstrap bundle-median SD of <code>simple_rand</code> is
{fb_sd:.0f} {MEAS} against a margin of {fb_margin:.0f} between its median and the proposed threshold. A bundle of 25 there would take about
{25 * bud['m=8000,n=8000,poly=true|sketchy']['wall_s_median'] / 60:.0f} minutes of T4 time with <code>sketchy</code> {EST} (25 × the measured median wall time per nonce). A looser alternative for <code>min_active_quality</code> is 500 000 on every
track, the score at the literature bound ‖A − CUR‖ = (k+1)·optimal {EST} (derived, not run: q = k+1 gives z = 1 and score 1/(1+1) = 0.5); both baselines clear it on every measured nonce (lowest measured quality {min_q_all}).</p>
{prop_table}""")

# ---------------- budget ----------------
rows = []
for t in TRACKS:
    for a in ALGOS:
        b = bud.get(f"{t}|{a}")
        if not b: continue
        rows.append([t, a, sci(b["total_fuel_median"]), sci(b["total_fuel_max"]), sci(b["need_w_k_max"]), sci(b["need_w_kc_max"]), f"{b['wall_s_median']:.1f}"])
P.append(f"""<h2>7. max_fuel_budget</h2>
<p>"Needed" = the smallest budget at which no sub-instance of that run would time out under the given weights:
max_i fuel_i·Σw / w_i {MEAS}.</p>
{table(["track", "algorithm", "total fuel median", "total fuel max", "needed, w = k (max over nonces)", f"needed, w = k+{C}", "wall s (median)"], rows)}
<p>The largest need is {sci(need_kc)} ({need_kc_cell}, w = k+{C}) {MEAS}. Proposal: <code>max_fuel_budget = {BUDGET:.0e}</code> {EST}.
It gives {BUDGET / need_kc:.1f}x headroom over default-hyperparameter <code>sketchy</code> on its worst measured 8000² nonce, so a solver can run
more trials or iterations than the baseline. On the smaller tracks benchmarkers choose their own <code>fuel_budget</code> below this cap. If a solver
spent the whole {BUDGET:.0e} at sketchy's fuel rate on the 8000² track, its solve time would be about
{BUDGET / FUEL_RATE_8000:.0f} s per nonce on a T4 {EST} (sketchy's rate there is {sci(FUEL_RATE_8000)} fuel per second of solve time {MEAS}, median total fuel / mean Σ solve time).
Unmetered cuSOLVER work (section 5) can make the real time longer. The spec's example value of 5e12 would give
{5e12 / need_kc:.1f}x headroom.</p>""")

# ---------------- backend entry ----------------
P.append(f"""<h2>8. Proposed <code>challenges.c009</code> entry for tig-backend <code>config/test.json</code> {EST}</h2>
<p>Track keys use the serialized <code>Track</code> form, which sorts keys (<code>m=..,n=..,poly=..</code>); spec §5.9's
<code>n=..,m=..</code> example is wrong. The fields below are those this calibration covers. The remaining <code>ChallengeConfig</code> fields
(<code>submission_delay_multiplier</code>, <code>num_samples_gte_average</code>, <code>num_samples_lt_average</code>, <code>lifespan_period</code>,
<code>per_nonce_fee</code>, <code>base_fee</code>, <code>max_qualifiers_per_track</code>, <code>legacy_multiplier_span</code>,
<code>min_num_bundles</code>, <code>challenge_owner</code>) are the Foundation's to set, for example copied from another GPU challenge.</p>
<pre>{html.escape(json.dumps(backend, indent=2))}</pre>""")

# ---------------- weight change, concerns ----------------
P.append(f"""<h2>9. What changes if the owner approves</h2>
<p>One line in <code>sub_instance_fuel_weights</code> (<code>tig-challenges/src/cur_decomposition/mod.rs</code>): return
<code>md.target_k as u64 + {C}</code> instead of <code>md.target_k as u64</code>, and update the test
<code>weights_are_target_ks_and_positive</code> to expect <code>target_k + {C}</code>. Weights stay ≥ 1. Nothing was changed in this task.</p>
<h2>10. Limits of these measurements</h2>
<ul>
<li>Two algorithms only, at default hyperparameters. The weight constant {C} and the budget headroom are fitted to them; other solvers
will have other fuel profiles (for example, sketchy's fuel grows faster than linearly in k on every track, while simple_rand's is linear).</li>
<li>{nmin}{'' if nmin == nmax else '–' + str(nmax)} nonces per cell. Quality tails (and so <code>min_active_quality</code>) come from that many samples.</li>
<li>Timings are T4 timings from one box, inside one container per job; other GPUs differ. Fuel is GPU-independent for these algorithms
as far as tested (not re-tested here).</li>
<li>The GPU-time split comes from a patched build that synchronises at every bracket; GPU time per call is accurate, overall wall time is not.</li>
<li>Overhead includes rebuilding both shared bases in each child (spec §5.4). A design that generated all eight sub-instances in one process
would save most of the generation column, at the cost of the isolation the child processes give.</li>
</ul>
</body></html>""")

open(DEST, "w").write("\n".join(P))
print("wrote", DEST)
