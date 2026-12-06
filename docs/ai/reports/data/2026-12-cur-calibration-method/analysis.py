"""Task 8 analysis: reads the grid and CUDA-event JSONL, writes summary JSON and PNG figures.

Usage: python analysis.py <grid.jsonl> <ev.jsonl> <outdir>
"""
import json, re, sys, os, math, statistics, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GRID, EV, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
TRACKS = ["m=2000,n=3000,poly=false", "m=4000,n=4000,poly=false", "m=2000,n=2000,poly=true",
          "m=2000,n=3000,poly=true", "m=8000,n=8000,poly=true"]
ALGOS = ["sketchy", "simple_rand"]
COL = {"m=2000,n=3000,poly=false": "#1f77b4", "m=4000,n=4000,poly=false": "#ff7f0e",
       "m=2000,n=2000,poly=true": "#2ca02c", "m=2000,n=3000,poly=true": "#d62728",
       "m=8000,n=8000,poly=true": "#9467bd"}
RX_SUB = re.compile(r"sub-instance (\d+): exit=(\S+), cap=(\d+), fuel=(\S+), complete=(\w+), timed_out=(\w+)")
RX_KV = re.compile(r"(\w+)=(\S+)")


def mn(track):
    d = dict(kv.split("=") for kv in track.split(","))
    return int(d["m"]), int(d["n"]), d["poly"] == "true"


def parse(rec):
    subs = collections.defaultdict(dict)
    ev = {}
    parent_loop = None
    for line in rec["rt_stderr"]:
        m = RX_SUB.match(line)
        if m:
            i = int(m.group(1))
            subs[i].update(exit=m.group(2), cap=int(m.group(3)),
                           fuel=None if m.group(4) == "none" else int(m.group(4)),
                           complete=m.group(5) == "true", timed_out=m.group(6) == "true")
            continue
        if line.startswith("T8META") or line.startswith("T8CHILD") or line.startswith("T8PARENT"):
            kv = dict(RX_KV.findall(line))
            if "loop_us" in kv:
                parent_loop = int(kv["loop_us"])
                continue
            i = int(kv.pop("sub"))
            pre = "meta_" if line.startswith("T8META") else ""
            for k, v in kv.items():
                subs[i][pre + k] = int(v)
            continue
        if line.startswith("T8EV "):
            # one per child, in sub-instance order; the child's T8CHILD line follows it
            ev.setdefault("_pending", []).append(json.loads(line[5:]))
    if "_pending" in ev:
        for i, e in enumerate(ev.pop("_pending")):
            subs[i]["ev"] = e
    q = None
    for l in rec.get("vf_stdout", []):
        if l.startswith("quality:"):
            q = int(l.split(":")[1])
    return dict(subs), parent_loop, q


def load(path):
    runs, discarded = [], []
    if not os.path.exists(path):
        return runs, discarded
    for line in open(path):
        rec = json.loads(line)
        subs, loop, q = parse(rec)
        reasons = []
        if rec["rt_exit"] != 0: reasons.append(f"runtime exit {rec['rt_exit']}")
        if len(subs) != 8 or any("cap" not in subs.get(i, {}) for i in range(8)):
            reasons.append("not 8 sub-instance lines")
        else:
            for i in range(8):
                s = subs[i]
                if s["timed_out"]: reasons.append(f"sub {i} timed_out")
                if s["fuel"] is None or s["fuel"] >= s["cap"]: reasons.append(f"sub {i} fuel>=cap")
        if q is None: reasons.append(f"no verifier quality (vf_exit {rec['vf_exit']})")
        m, n, poly = mn(rec["track"])
        run = dict(track=rec["track"], algo=rec["algo"], nonce=rec["nonce"], m=m, n=n, poly=poly,
                   wall_us=rec["wall_us"], loop_us=loop, quality=q, subs=subs,
                   fuel_consumed=rec.get("fuel_consumed"), budget=rec["fuel_budget"])
        (discarded if reasons else runs).append((run, reasons) if reasons else run)
    return runs, discarded


runs, discarded = load(GRID)
evruns, evdiscarded = load(EV)
S = {"n_runs_valid": len(runs), "n_runs_discarded": len(discarded),
     "discarded": [dict(track=r["track"], algo=r["algo"], nonce=r["nonce"], reasons=why) for r, why in discarded],
     "n_ev_valid": len(evruns), "n_ev_discarded": len(evdiscarded),
     "ev_discarded": [dict(track=r["track"], algo=r["algo"], nonce=r["nonce"], reasons=why) for r, why in evdiscarded]}
gq = {(r["track"], r["algo"], r["nonce"]): r["quality"] for r in runs}
S["ev_quality_matches_grid"] = f'{sum(1 for r in evruns if gq.get((r["track"], r["algo"], r["nonce"])) == r["quality"])}/{len(evruns)}'
cells = collections.Counter((r["track"], r["algo"]) for r in runs)
S["cells"] = {f"{t}|{a}": cells[(t, a)] for t in TRACKS for a in ALGOS}
S["nonces"] = {f"{t}|{a}": sorted(r["nonce"] for r in runs if r["track"] == t and r["algo"] == a) for t in TRACKS for a in ALGOS}

# consistency: the parent's fuel_consumed equals the sum of min(fuel_i, cap_i+1)
S["fuel_sum_matches_output"] = all(
    r["fuel_consumed"] == sum(min(s["fuel"], s["cap"] + 1) for s in r["subs"].values()) for r in runs)
# the child's T8CHILD consumed equals the parent's fuel line (no timeouts)
S["child_consumed_matches_parent"] = all(
    s["consumed"] == s["fuel"] for r in runs for s in r["subs"].values())
S["meta_target_k_matches_child"] = all(
    s["target_k"] == s["meta_target_k"] for r in runs for s in r["subs"].values())


def split_fuel(budget, w):
    W = sum(w); caps = [budget * x // W for x in w]
    caps[-1] += budget - sum(caps)
    return caps
# the caps the runtime used are split_fuel(budget, target_k): confirms w_i = target_k_i in the measured build
S["caps_equal_split_of_target_k"] = all(
    [r["subs"][i]["cap"] for i in range(8)] == split_fuel(r["budget"], [r["subs"][i]["target_k"] for i in range(8)])
    for r in runs)
S["max_fuel_over_cap"] = max(s["fuel"] / s["cap"] for r in runs for s in r["subs"].values())

# ---------------- Step 1: overhead ----------------
ov = {}
for a in ALGOS:
    for t in TRACKS:
        rs = [r for r in runs if r["track"] == t and r["algo"] == a]
        if not rs: continue
        rows = []
        for r in rs:
            ss = [r["subs"][i] for i in range(8)]
            solve = sum(s["solve_us"] for s in ss)
            cw = sum(s["child_wall_us"] for s in ss)
            ctx = sum(s["ctx_us"] for s in ss); gen = sum(s["gen_us"] for s in ss)
            fin = sum(s["final_us"] for s in ss)
            other = cw - ctx - gen - solve - fin
            rows.append(dict(wall=r["wall_us"], solve=solve, overhead=r["wall_us"] - solve, ctx=ctx, gen=gen,
                             final=fin, child_other=other, parent=r["wall_us"] - cw))
        def agg(k):
            v = [x[k] / 1e6 for x in rows]
            return dict(mean=statistics.mean(v), min=min(v), max=max(v))
        ov[f"{t}|{a}"] = {k: agg(k) for k in rows[0]} | {"n": len(rows)}
        ov[f"{t}|{a}"]["overhead_per_child_s"] = statistics.mean(x["overhead"] / 8e6 for x in rows)
        ov[f"{t}|{a}"]["overhead_share"] = statistics.mean(x["overhead"] / x["wall"] for x in rows)
S["overhead"] = ov

# ---------------- Step 2: fuel vs weights ----------------
rows = []
for r in runs:
    for i in range(8):
        s = r["subs"][i]
        rows.append(dict(track=r["track"], algo=r["algo"], nonce=r["nonce"], m=r["m"], n=r["n"], poly=r["poly"],
                         sub=i, true_rank=s["meta_true_rank"], k=s["target_k"], fuel=s["fuel"], cap=s["cap"],
                         cpu=s["cpu_fuel"], gpu=s["gpu_fuel"], so_pending=s["so_pending_raw"],
                         rt_pending=s["rt_pending_raw"]))
S["n_subinstance_rows"] = len(rows)

CANDS = {
    "k": lambda x: x["k"],
    "k^2": lambda x: x["k"] ** 2,
    "k(m+n)": lambda x: x["k"] * (x["m"] + x["n"]),
    "k^2(m+n)": lambda x: x["k"] ** 2 * (x["m"] + x["n"]),
    "k·m·n": lambda x: x["k"] * x["m"] * x["n"],
}


def pearson(x, y):
    return float(np.corrcoef(np.array(x, float), np.array(y, float))[0, 1])


def share_ratios(rs, wf):
    """Per nonce: (fuel_i / sum fuel) / (w_i / sum w). 1 means the cap share matches the need."""
    out = []
    by = collections.defaultdict(list)
    for x in rs: by[(x["track"], x["algo"], x["nonce"])].append(x)
    infl = []
    for key, xs in by.items():
        F = sum(x["fuel"] for x in xs); W = sum(wf(x) for x in xs)
        rr = [(x["fuel"] / F) / (wf(x) / W) for x in xs]
        out += rr
        infl.append(max(rr))
    return out, infl


def fit_stats(rs, wf):
    w = [wf(x) for x in rs]; f = [x["fuel"] for x in rs]
    ratio = [fi / wi for fi, wi in zip(f, w)]
    sr, infl = share_ratios(rs, wf)
    within = []
    for t in TRACKS:
        sub = [x for x in rs if x["track"] == t]
        if len(sub) > 2: within.append(pearson([wf(x) for x in sub], [x["fuel"] for x in sub]))
    # least-squares fuel = a + b w within each track; intercept share a / (a + b * median w)
    ishares = []
    for t in TRACKS:
        sub = [x for x in rs if x["track"] == t]
        if len(sub) < 3: continue
        ww = np.array([wf(x) for x in sub], float); ff = np.array([x["fuel"] for x in sub], float)
        A = np.vstack([np.ones(len(ww)), ww]).T
        (a0, b0), *_ = np.linalg.lstsq(A, ff, rcond=None)
        ishares.append(float(a0 / (a0 + b0 * np.median(ww))))
    return dict(r_pooled=pearson(w, f), r_within_track_min=min(within) if within else None,
                r_within_track_mean=statistics.mean(within) if within else None,
                ratio_maxmin=max(ratio) / min(ratio), ratio_cv=statistics.pstdev(ratio) / statistics.mean(ratio),
                share_ratio_min=min(sr), share_ratio_max=max(sr),
                share_ratio_cv=statistics.pstdev(sr) / statistics.mean(sr),
                budget_inflation_max=max(infl), budget_inflation_median=statistics.median(infl),
                intercept_share_within_track=ishares)


# affine k + c: grid search c minimising the worst budget inflation
def best_c(rs):
    best = None
    for c in range(0, 1001):
        _, infl = share_ratios(rs, lambda x, c=c: x["k"] + c)
        v = max(infl)
        if best is None or v < best[1]: best = (c, v)
    return best

fits = {}
cfit = {}
for a in ALGOS + ["both"]:
    rs = [x for x in rows if a == "both" or x["algo"] == a]
    if not rs: continue
    c, v = best_c(rs)
    cfit[a] = dict(c=c, inflation=v)
for a in ALGOS + ["both"]:
    rs = [x for x in rows if a == "both" or x["algo"] == a]
    if not rs: continue
    cands = dict(CANDS)
    cands[f"k+{cfit['both']['c']} (fit, both)"] = lambda x, c=cfit["both"]["c"]: x["k"] + c
    if a != "both":
        cands[f"k+{cfit[a]['c']} (fit, {a})"] = lambda x, c=cfit[a]["c"]: x["k"] + c
    cands["(k+c)·m·n, c=fit both"] = lambda x, c=cfit["both"]["c"]: (x["k"] + c) * x["m"] * x["n"]
    fits[a] = {name: fit_stats(rs, wf) for name, wf in cands.items()}
S["fits"] = fits
S["c_fit"] = cfit

# per-track fit of c for sketchy and simple_rand (does c depend on m, n?)
S["c_fit_per_track"] = {}
for a in ALGOS:
    for t in TRACKS:
        rs = [x for x in rows if x["algo"] == a and x["track"] == t]
        if rs:
            c, v = best_c(rs)
            S["c_fit_per_track"][f"{t}|{a}"] = dict(c=c, inflation=v)

# ---------------- Step 2b: fuel split and lost pending fuel ----------------
split = {}
for a in ALGOS:
    for t in TRACKS:
        rs = [x for x in rows if x["algo"] == a and x["track"] == t]
        if not rs: continue
        F = sum(x["fuel"] for x in rs)
        lost = sum(x["so_pending"] / 20 for x in rs)
        split[f"{t}|{a}"] = dict(cpu_share=sum(x["cpu"] for x in rs) / F, gpu_share=sum(x["gpu"] for x in rs) / F,
                                 lost_pending_fuel_over_charged=lost / F,
                                 lost_pending_max_per_sub=max((x["so_pending"] / 20) / x["fuel"] for x in rs),
                                 rt_pending_nonzero=sum(1 for x in rs if x["rt_pending"]),
                                 cpu_plus_gpu_equals_fuel=all(x["cpu"] + x["gpu"] == x["fuel"] for x in rs))
S["fuel_split"] = split

METERED = ["sgemm", "sgemm_challenge", "alg_kernel"]
UNMETERED = ["cusolver", "other_cublas", "other_cublas_challenge", "cusolver_challenge_thin_qr", "challenge_kernel"]
evs = {}
for a in ALGOS:
    for t in TRACKS:
        rs = [r for r in evruns if r["track"] == t and r["algo"] == a]
        if not rs: continue
        tot = collections.Counter()
        span = 0.0; wall = 0.0; solve_us = 0
        for r in rs:
            for i in range(8):
                e = r["subs"][i].get("ev", {})
                for k, v in e.items():
                    if k == "wall_ms": wall += v; continue
                    tot[k] += v[0]
                span += e.get("total_solve", [0])[0]
                solve_us += r["subs"][i].get("solve_us", 0)
        met = sum(tot[k] for k in METERED); unm = sum(tot[k] for k in UNMETERED)
        evs[f"{t}|{a}"] = dict(n=len(rs), metered_ms=met, unmetered_ms=unm,
                               unmetered_share=unm / (met + unm) if met + unm else None,
                               by_cat_ms={k: tot[k] for k in METERED + UNMETERED},
                               evalfnorm_ms=tot["total_evaluate_fast_fnorm"], solve_span_ms=span,
                               bracketed_share_of_span=(met + unm) / span if span else None,
                               solve_wall_ms=wall)
S["gpu_time_split"] = evs

# ---------------- Step 2c: quality ----------------
qual = {}
NB_CAP = 49          # largest bundle size searched
NB_FALLBACK = 5      # used only where no odd N in 3..NB_CAP meets the rule
N_LIST = list(range(1, NB_CAP + 1, 2))
for ti, t in enumerate(TRACKS):
    for ai, a in enumerate(ALGOS):
        q = sorted(r["quality"] for r in runs if r["track"] == t and r["algo"] == a)
        if not q: continue
        boot = {}
        for N in N_LIST:
            # independent stream per (track, algorithm, N), so adding or removing N values changes no other value
            rng = np.random.default_rng([12345, ti, ai, N])
            meds = np.median(rng.choice(q, size=(20000, N), replace=True), axis=1)
            boot[N] = dict(sd=float(np.std(meds)), p01=float(np.percentile(meds, 1)), p05=float(np.percentile(meds, 5)))
        qual[f"{t}|{a}"] = dict(n=len(q), min=q[0], median=float(np.median(q)), max=q[-1],
                               mean=statistics.mean(q), sd=statistics.pstdev(q), boot=boot)
S["quality"] = qual
# per-nonce paired difference sketchy - simple_rand
paired = {}
for t in TRACKS:
    d = {}
    for r in runs:
        if r["track"] == t: d.setdefault(r["nonce"], {})[r["algo"]] = r["quality"]
    diffs = [v["sketchy"] - v["simple_rand"] for v in d.values() if len(v) == 2]
    if diffs:
        paired[t] = dict(n=len(diffs), mean=statistics.mean(diffs), min=min(diffs), max=max(diffs),
                         sketchy_better=sum(1 for x in diffs if x > 0))
S["quality_paired_diff"] = paired

# proposals (judgments, labelled ESTIMATE in the report)
prop = {}
for t in TRACKS:
    qs = qual.get(f"{t}|simple_rand"); qk = qual.get(f"{t}|sketchy"); pd = paired.get(t)
    if not (qs and qk and pd): continue
    mq = int(qs["min"] // 10000 * 10000)
    gap = pd["mean"]
    nb = None
    for N in range(3, NB_CAP + 1, 2):  # smallest odd N >= 3 (one outlier cannot set the median)
        if max(qk["boot"][N]["sd"], qs["boot"][N]["sd"]) <= gap / 4:
            nb = N; break
    sd_at = {N: max(qk["boot"][N]["sd"], qs["boot"][N]["sd"]) for N in range(3, NB_CAP + 1, 2)}
    prop[t] = dict(min_active_quality=mq, num_nonces_per_bundle_rule=nb,
                   num_nonces_per_bundle=nb if nb else NB_FALLBACK, fallback=nb is None, gap=gap,
                   sd_nonce=max(qk["sd"], qs["sd"]),
                   sd_before=(nb - 2, sd_at[nb - 2]) if nb and nb > 3 else None,
                   sd_at_choice=sd_at[nb] if nb else None, sd_at_cap=sd_at[NB_CAP])
S["proposal_quality"] = prop
S["nb_rule"] = dict(cap=NB_CAP, fallback=NB_FALLBACK, start=3)

# held-out check of c: fit on one half of the nonces (both algorithms), evaluate worst inflation on the other half
def worst_infl(rs, c):
    return max(share_ratios(rs, lambda x, c=c: x["k"] + c)[1])
holdout = {}
for name, fit_sel in [("fit 0-12, test 13-24", lambda n: n <= 12), ("fit even, test odd", lambda n: n % 2 == 0)]:
    fr = [x for x in rows if fit_sel(x["nonce"])]; tr = [x for x in rows if not fit_sel(x["nonce"])]
    c_fit, infl_fit = best_c(fr)
    holdout[name] = dict(c=c_fit, fit_inflation=infl_fit, test_inflation=worst_infl(tr, c_fit),
                         test_inflation_w_k=worst_infl(tr, 0))
S["c_holdout"] = holdout

# ---------------- budget ----------------
bud = {}
for a in ALGOS:
    for t in TRACKS:
        rs = [r for r in runs if r["track"] == t and r["algo"] == a]
        if not rs: continue
        tot = [sum(s["fuel"] for s in r["subs"].values()) for r in rs]
        # budget needed so no sub-instance times out, under weights w=k (current) and w=k+c
        def need(r, wf):
            xs = [dict(k=r["subs"][i]["target_k"], m=r["m"], n=r["n"], fuel=r["subs"][i]["fuel"]) for i in range(8)]
            W = sum(wf(x) for x in xs)
            return max(x["fuel"] * W / wf(x) for x in xs)
        c = cfit["both"]["c"]
        bud[f"{t}|{a}"] = dict(total_fuel_max=max(tot), total_fuel_median=statistics.median(tot),
                               need_w_k_max=max(need(r, lambda x: x["k"]) for r in rs),
                               need_w_kc_max=max(need(r, lambda x, c=c: x["k"] + c) for r in rs),
                               wall_s_median=statistics.median(r["wall_us"] / 1e6 for r in rs))
S["budget"] = bud
json.dump(S, open(f"{OUT}/summary.json", "w"), indent=1, default=float)

# ---------------- figures ----------------
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

def short(t):
    m, n, poly = mn(t)
    return f"{m}x{n}\npoly={'T' if poly else 'F'}"


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=110, bbox_inches="tight"); plt.close(fig)

# F1 fuel vs k, per algo
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for ax, a in zip(axs, ALGOS):
    for t in TRACKS:
        xs = [x for x in rows if x["algo"] == a and x["track"] == t]
        ax.scatter([x["k"] for x in xs], [x["fuel"] for x in xs], s=10, color=COL[t], label=t, alpha=.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("target_k"); ax.set_ylabel("fuel per sub-instance"); ax.set_title(a)
axs[0].legend(fontsize=7)
save(fig, "fuel_vs_k")

# F2 fuel / (m·n) vs k, with the k+c line
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for ax, a in zip(axs, ALGOS):
    for t in TRACKS:
        xs = [x for x in rows if x["algo"] == a and x["track"] == t]
        ax.scatter([x["k"] for x in xs], [x["fuel"] / (x["m"] * x["n"]) for x in xs], s=10, color=COL[t], label=t, alpha=.8)
    ax.set_xlabel("target_k"); ax.set_ylabel("fuel / (m·n)"); ax.set_title(a)
    ax.set_xlim(left=0); ax.set_ylim(bottom=0)
axs[0].legend(fontsize=7)
save(fig, "fuel_per_mn_vs_k")

# F3 share ratio by candidate (within-nonce)
fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
c = cfit["both"]["c"]
cand_plot = {"k": CANDS["k"], "k^2": CANDS["k^2"], f"k+{c}": lambda x: x["k"] + c}
for ax, a in zip(axs, ALGOS):
    rs = [x for x in rows if x["algo"] == a]
    data = [share_ratios(rs, wf)[0] for wf in cand_plot.values()]
    ax.boxplot(data, whis=(0, 100))
    ax.set_xticks(range(1, len(cand_plot) + 1), list(cand_plot))
    ax.axhline(1, color="grey", lw=.8, ls="--")
    ax.set_yscale("log"); ax.set_title(a); ax.set_ylabel("(fuel share) / (cap share)")
save(fig, "share_ratio")

# F4 quality histograms per track
fig, axs = plt.subplots(1, 5, figsize=(16, 3.2))
for ax, t in zip(axs, TRACKS):
    for a, colr in zip(ALGOS, ["#1f77b4", "#ff7f0e"]):
        q = [r["quality"] for r in runs if r["track"] == t and r["algo"] == a]
        if q: ax.hist(q, bins=15, alpha=.6, color=colr, label=a)
    ax.set_title(t, fontsize=8); ax.set_xlabel("verifier quality")
axs[0].legend(fontsize=7); axs[0].set_ylabel("nonces")
save(fig, "quality_hist")

# F5 overhead stacked bars (per child mean), one panel per algorithm
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
parts = ["ctx", "gen", "final", "child_other", "solve"]
labels = {"ctx": "context+PTX load", "gen": "generation", "final": "final record", "child_other": "process start/dlopen/exit",
          "solve": "solve (entry_point)"}
x = np.arange(len(TRACKS))
for ax, a in zip(axs, ALGOS):
    bottom = np.zeros(len(TRACKS))
    for p in parts:
        v = np.array([ov.get(f"{t}|{a}", {}).get(p, {}).get("mean", 0) / 8 for t in TRACKS])
        ax.bar(x, v, bottom=bottom, label=labels[p]); bottom += v
    ax.set_xticks(x, [short(t) for t in TRACKS], fontsize=8)
    ax.set_ylabel("seconds per child (mean)"); ax.set_title(f"{a}: wall time per sub-instance child")
axs[0].legend(fontsize=7)
save(fig, "overhead")

# F6 GPU time split
if evs:
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    cats = METERED + UNMETERED
    for ax, a in zip(axs, ALGOS):
        bottom = np.zeros(len(TRACKS))
        for k in cats:
            v = []
            for t in TRACKS:
                e = evs.get(f"{t}|{a}")
                tot = (e["metered_ms"] + e["unmetered_ms"]) if e else 0
                v.append(e["by_cat_ms"][k] / tot if e and tot else 0)
            v = np.array(v)
            ax.bar(x, v, bottom=bottom, label=k + (" (metered)" if k in METERED else " (unmetered)"),
                   hatch=None if k in METERED else "//")
            bottom += v
        ax.set_xticks(x, [short(t) for t in TRACKS], fontsize=8)
        ax.set_title(a); ax.set_ylim(0, 1)
    axs[0].set_ylabel("share of bracketed GPU time")
    axs[1].legend(fontsize=6, loc="upper left", bbox_to_anchor=(1, 1))
    save(fig, "gpu_time_split")

print(json.dumps({k: S[k] for k in ["n_runs_valid", "n_runs_discarded", "cells", "fuel_sum_matches_output",
                                    "child_consumed_matches_parent", "meta_target_k_matches_child", "caps_equal_split_of_target_k", "max_fuel_over_cap", "c_fit"]}, indent=1))

# F7 worst-case budget inflation vs c for w = k + c
fig, ax = plt.subplots(figsize=(6.5, 3.6))
cs = list(range(0, 101))
curves = {}
for a, colr in zip(ALGOS + ["both"], ["#1f77b4", "#ff7f0e", "black"]):
    rs = [x for x in rows if a == "both" or x["algo"] == a]
    v = [max(share_ratios(rs, lambda x, c=c: x["k"] + c)[1]) for c in cs]
    med = [statistics.median(share_ratios(rs, lambda x, c=c: x["k"] + c)[1]) for c in cs]
    curves[a] = dict(max=v, median=med)
    ax.plot(cs, v, color=colr, label=f"{a}: worst nonce")
    ax.plot(cs, med, color=colr, ls=":", label=f"{a}: median nonce")
ax.set_xlabel("c in w = target_k + c"); ax.set_ylabel("budget / total fuel needed\nso no sub-instance times out")
ax.legend(fontsize=7); ax.set_ylim(bottom=1)
save(fig, "inflation_vs_c")
S["inflation_curves"] = {"c": cs, **curves}
json.dump(S, open(f"{OUT}/summary.json", "w"), indent=1, default=float)
