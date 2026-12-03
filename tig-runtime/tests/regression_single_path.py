#!/usr/bin/env python3
"""Byte-identical regression check for challenges c001-c008 (single-path runtime and verifier).

Builds tig-runtime and tig-verifier from an "old" tree (blank_slate @ 8732c632) and a "new" tree
(this branch) for each of c001-c008, runs nonces 0, 1, 2 of one upstream algorithm per challenge
under both, and compares: the <nonce>.json bytes, the runtime exit code, and the verifier stdout
and exit code. A (challenge, nonce) pair is IDENTICAL only if all of those match.

Runs on the GPU host (tig-gpu), not in a container: it drives two containers with `docker exec`
(`t7-old` mounts the old tree at /workspace, `t7-new` mounts the new tree). Standard library only,
Python 3.9 compatible. All builds and runs use one image (the hypergraph dev image) with
`-e CHALLENGE=<name>`.

Usage (on the host):
  git -C /data/tig-monorepo worktree add --detach /data/tig-monorepo-base 8732c632
  git -C /data/tig-monorepo fetch https://github.com/tig-foundation/tig-monorepo.git main:refs/regress/upstream
  regression_single_path.py all                     # build old+new, compare, write results
  # add --expect-new-head <sha> to compare/all: aborts unless the new tree is at that commit
  regression_single_path.py build --which new --variant new-mut1 --challenges vector_search
  regression_single_path.py compare --new-variant new-mut1 --use-chosen --tag mut1
  regression_single_path.py cleanup                 # remove containers, chown trees

Algorithm choice: the tarballs of upstream/main (git ref refs/regress/upstream by default; FETCH_HEAD is overwritten by other fetches) for a challenge are
ordered by newest commit time (ties: name, descending). The first of the newest 3 for which at
least one nonce exits 0 under both binaries (and none is nondeterministic) is used. Fuel tiers: first
the runtime's default --fuel; if no tarball qualifies there, --fuel 100000000000 (real GPU algorithms
run out of fuel at the default and exit 84/87/139). A DIFFERENT row is re-checked by running the old
binary a second time; if old differs from old, the row is NONDETERMINISTIC (wall-clock dependent
algorithm) and the tarball does not qualify. `compare --use-chosen` reuses the saved choice.
Binaries are copied to <bin-root>/<variant>/<name>/ straight after each build (every feature build
overwrites target/release), and are run from there.

Exit code: 0 if every compared row is IDENTICAL and every challenge qualified, else 1.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time

IMAGE = "ghcr.io/tig-foundation/tig-monorepo/hypergraph/dev:0.0.8"
OLD_TREE = "/data/tig-monorepo-base"
NEW_TREE = "/data/tig-monorepo"
BIN_ROOT = "/data/regress-bin"
ALGS = "/data/regress-algs"
WORK = "/data/regress-work"
RESULTS = "/data/regress-results"
OLD_HEAD = "8732c632a3ac0f3553cc9bde0de87e51bae86a38"
EXPECT_CUDARC = {"old": "b3fccf50", "new": "325f9f59"}  # cudarc rev prefixes in each tree's Cargo.lock
RAND_HASH = "regress"
NONCES = (0, 1, 2)
MAX_TARBALLS = 3
RUN_TIMEOUT = 900  # seconds per runtime or verifier invocation (SIGKILL inside the container; rc 137 never qualifies)

# (id, name, track, needs ptx)
CHALLENGES = [
    ("c001", "satisfiability", "n_vars=5000,ratio=4267", False),
    ("c002", "vehicle_routing", "n_nodes=600", False),
    ("c003", "knapsack", "n_items=1000,budget=5", False),
    ("c004", "vector_search", "n_queries=7000", True),
    ("c005", "hypergraph", "n_h_edges=10000", True),
    ("c006", "neuralnet_optimizer", "n_hidden=4", True),
    ("c007", "job_scheduling", "n=50,s=flow_shop", False),
    ("c008", "energy_arbitrage", "s=baseline", False),
]
BY_NAME = {c[1]: c for c in CHALLENGES}


def settings_for(cid, track):
    return json.dumps({"algorithm_id": "", "challenge_id": cid, "track_id": track,
                       "block_id": "", "player_id": ""}, separators=(",", ":"))


def sh(cmd, **kw):
    kw.setdefault("capture_output", True)
    kw.setdefault("text", True)
    return subprocess.run(cmd, **kw)


def log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


# ---------------------------------------------------------------- containers

def container_name(tree):
    return "t7-" + tree


def start_containers():
    for tree, path in (("old", OLD_TREE), ("new", NEW_TREE)):
        sh(["docker", "rm", "-f", container_name(tree)])
        r = sh(["docker", "run", "-d", "--name", container_name(tree), "--gpus", "all",
                "-v", path + ":/workspace", "-v", "/data:/data",
                "-v", "/data/cargo-registry:/root/.cargo/registry",
                "-v", "/data/cargo-git:/root/.cargo/git", "-w", "/workspace", IMAGE,
                "sleep", "infinity"])
        if r.returncode != 0:
            sys.exit("cannot start container %s: %s" % (container_name(tree), r.stderr))


def dx(tree, cmd, challenge, timeout=None):
    """docker exec in the tree's container. `timeout` kills with SIGKILL inside the container."""
    inner = list(cmd)
    if timeout:
        inner = ["timeout", "-s", "KILL", str(timeout)] + inner
    return sh(["docker", "exec", "-e", "CHALLENGE=" + challenge, "-w", "/workspace",
               container_name(tree)] + inner)


def tree_of(variant):
    return "old" if variant == "old" else "new"


def cleanup():
    for tree in ("old", "new"):
        sh(["docker", "exec", container_name(tree), "chown", "-R", "1000:1000", "/workspace",
            "/root/.cargo/registry", "/root/.cargo/git"])
        sh(["docker", "rm", "-f", container_name(tree)])
    log("containers removed, trees chowned")


# ---------------------------------------------------------------- build

def git_head(tree_path):
    r = sh(["git", "-C", tree_path, "rev-parse", "HEAD"])
    if r.returncode != 0:
        sys.exit("git rev-parse failed in %s: %s" % (tree_path, r.stderr))
    return r.stdout.strip()


def cudarc_rev(tree_path):
    """The commit of the cudarc package in the tree's Cargo.lock (host-side read)."""
    lines = open(os.path.join(tree_path, "Cargo.lock")).read().split("\n")
    for i, l in enumerate(lines):
        if l == 'name = "cudarc"':
            for m in lines[i + 1:i + 4]:
                if m.startswith("source = "):
                    return m.split("#")[-1].rstrip('"')
    return None


def sha256_file(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def tree_dirty(tree_path):
    r = sh(["git", "-C", tree_path, "status", "--porcelain", "--", "tig-runtime", "tig-verifier",
            "tig-challenges", "tig-binary", "Cargo.lock", "Cargo.toml"])
    return bool(r.stdout.strip())


def build_one(variant, name):
    tree = tree_of(variant)
    t0 = time.time()
    r = dx(tree, ["bash", "-lc",
                  "cargo build -r -p tig-runtime -p tig-verifier --features " + name],
           name)
    if r.returncode != 0:
        log("BUILD FAILED %s %s: %s" % (variant, name, (r.stdout + r.stderr)[-1500:]))
        return False
    dest = os.path.join(BIN_ROOT, variant, name)
    shutil.rmtree(dest, ignore_errors=True)
    os.makedirs(dest)
    tree_path = OLD_TREE if tree == "old" else NEW_TREE
    for b in ("tig-runtime", "tig-verifier"):
        shutil.copy2(os.path.join(tree_path, "target", "release", b), os.path.join(dest, b))
    json.dump({"tree": tree_path, "head": git_head(tree_path), "cudarc": cudarc_rev(tree_path),
               "dirty": tree_dirty(tree_path)}, open(os.path.join(dest, "provenance.json"), "w"))
    log("built %s %s in %.0fs" % (variant, name, time.time() - t0))
    return True


def cmd_build(args):
    start_containers()
    names = args.challenges or [c[1] for c in CHALLENGES]
    variants = []
    for w in args.which.split(","):
        variants.append(args.variant if (w == "new" and args.variant) else w)
    ok = {}

    def worker(variant):
        ok[variant] = all(build_one(variant, n) for n in names)

    threads = [threading.Thread(target=worker, args=(v,)) for v in variants]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return 0 if all(ok.values()) else 1


# ---------------------------------------------------------------- algorithms

def candidates(upstream, max_tarballs=MAX_TARBALLS):
    path = os.path.join(WORK, "candidates-%d.json" % max_tarballs)
    if os.path.exists(path):
        return json.load(open(path))
    out = {}
    for _, name, _, _ in CHALLENGES:
        r = sh(["git", "-C", NEW_TREE, "ls-tree", "-r", "--name-only", upstream,
                "tig-algorithms/lib/" + name + "/"])
        paths = [p for p in r.stdout.split("\n") if p.endswith(".tar.gz")]
        rows = []
        for p in paths:
            ct = int(sh(["git", "-C", NEW_TREE, "log", "-1", "--format=%ct", upstream, "--", p]).stdout)
            rows.append((ct, os.path.basename(p)[:-len(".tar.gz")], p))
        rows.sort(reverse=True)
        out[name] = rows[:max_tarballs]
    os.makedirs(WORK, exist_ok=True)
    json.dump(out, open(path, "w"), indent=1)
    return out


def extract(upstream, name, row):
    ct, alg, p = row
    d = os.path.join(ALGS, name, alg)
    so = ptx = None
    if not os.path.isdir(d):
        os.makedirs(d)
        tgz = os.path.join(d, alg + ".tar.gz")
        with open(tgz, "wb") as f:
            r = subprocess.run(["git", "-C", NEW_TREE, "show", upstream + ":" + p], stdout=f)
        if r.returncode != 0:
            sys.exit("git show failed for " + p)
        head = open(tgz, "rb").read(200)
        if head.startswith(b"version https://git-lfs"):
            # The tarball is an LFS pointer: download the object at the same commit and check it.
            fields = dict(l.split(" ", 1) for l in head.decode().strip().split("\n"))
            oid = fields["oid"].split(":", 1)[1].strip()
            sha_ref = sh(["git", "-C", NEW_TREE, "rev-parse", upstream]).stdout.strip()
            url = "https://media.githubusercontent.com/media/tig-foundation/tig-monorepo/%s/%s" % (sha_ref, p)
            r = sh(["curl", "-fsSL", "--retry", "3", "-o", tgz, url])
            if r.returncode != 0 or sha(tgz) != oid:
                sys.exit("LFS download failed or sha256 mismatch for %s (want %s)" % (p, oid))
        with tarfile.open(tgz) as t:
            for m in t.getmembers():
                if not m.isfile():
                    continue
                base = os.path.basename(m.name)
                top = m.name.lstrip("./").split("/")[0]
                if (top == "amd64" and base.endswith(".so")) or (top == "ptx" and base.endswith(".ptx")):
                    with open(os.path.join(d, base), "wb") as f:
                        f.write(t.extractfile(m).read())
    for f in os.listdir(d):
        if f.endswith(".so"):
            so = os.path.join(d, f)
        if f.endswith(".ptx"):
            ptx = os.path.join(d, f)
    return so, ptx


# ---------------------------------------------------------------- run and compare

def sha(path):
    if not os.path.exists(path):
        return None
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def run_variant(variant, cid, name, track, needs_ptx, so, ptx, nonce, tag, fuel=None, rep=0):
    tree = tree_of(variant)
    bdir = os.path.join(BIN_ROOT, variant, name)
    out = os.path.join(WORK, tag, variant, name, str(nonce) + ("" if rep == 0 else "-rep%d" % rep))
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    settings = settings_for(cid, track)
    rt = [os.path.join(bdir, "tig-runtime"), settings, RAND_HASH, str(nonce), so, "--output", out]
    if needs_ptx:
        rt += ["--ptx", ptx]
    if fuel is not None:
        rt += ["--fuel", str(fuel)]
    t0 = time.time()
    r = dx(tree, rt, name, timeout=RUN_TIMEOUT)
    res = {"rt_rc": r.returncode, "rt_stderr": r.stderr, "rt_wall": round(time.time() - t0, 1)}
    jp = os.path.join(out, "%d.json" % nonce)
    res["json_sha"] = sha(jp)
    res["json_len"] = os.path.getsize(jp) if os.path.exists(jp) else None
    if res["json_sha"] is not None:
        vf = [os.path.join(bdir, "tig-verifier"), settings, RAND_HASH, str(nonce), jp]
        if needs_ptx:
            vf += ["--ptx", ptx]
        v = dx(tree, vf, name, timeout=RUN_TIMEOUT)
        res["vf_rc"], res["vf_stdout"], res["vf_stderr"] = v.returncode, v.stdout, v.stderr
    else:
        res["vf_rc"], res["vf_stdout"], res["vf_stderr"] = None, None, None
    return res


def diff_fields(old, new):
    d = []
    if old["json_sha"] != new["json_sha"]:
        d.append("json bytes")
    if old["rt_rc"] != new["rt_rc"]:
        d.append("runtime rc")
    if old["vf_rc"] != new["vf_rc"]:
        d.append("verifier rc")
    if old["vf_stdout"] != new["vf_stdout"]:
        d.append("verifier stdout")
    return d


def compare_rows(old, new):
    same = (old["rt_rc"] == new["rt_rc"] and old["json_sha"] == new["json_sha"]
            and old["vf_rc"] == new["vf_rc"] and old["vf_stdout"] == new["vf_stdout"])
    return "IDENTICAL" if same else "DIFFERENT"


def provenance(args, names):
    """Assert and collect build provenance for the old and new variants. Aborts on a mismatch."""
    out = {"old_variant": args.old_variant, "new_variant": args.new_variant,
           "old_tree_head_now": git_head(OLD_TREE), "new_tree_head_now": git_head(NEW_TREE),
           "binaries": {}, "builds": {}}
    if out["old_tree_head_now"] != OLD_HEAD:
        sys.exit("PROVENANCE: old tree HEAD %s != %s" % (out["old_tree_head_now"], OLD_HEAD))
    if args.expect_new_head and out["new_tree_head_now"] != args.expect_new_head:
        sys.exit("PROVENANCE: new tree HEAD %s != expected %s" % (out["new_tree_head_now"], args.expect_new_head))
    if out["new_tree_head_now"] == out["old_tree_head_now"]:
        sys.exit("PROVENANCE: old and new trees are at the same commit")
    for kind, variant in (("old", args.old_variant), ("new", args.new_variant)):
        for name in names:
            d = os.path.join(BIN_ROOT, variant, name)
            pj = os.path.join(d, "provenance.json")
            if not os.path.exists(pj):
                sys.exit("PROVENANCE: %s missing (rebuild with `build`)" % pj)
            b = json.load(open(pj))
            out["builds"][variant + "/" + name] = b
            want_head = OLD_HEAD if kind == "old" else out["new_tree_head_now"]
            if b["head"] != want_head:
                sys.exit("PROVENANCE: %s built at %s, want %s" % (variant + "/" + name, b["head"], want_head))
            if not (b["cudarc"] or "").startswith(EXPECT_CUDARC[kind]):
                sys.exit("PROVENANCE: %s cudarc %s, want %s*" % (variant + "/" + name, b["cudarc"], EXPECT_CUDARC[kind]))
            for bn in ("tig-runtime", "tig-verifier"):
                out["binaries"]["%s/%s/%s" % (variant, name, bn)] = sha256_file(os.path.join(d, bn))
    olds = {v for k, v in out["binaries"].items() if k.startswith(args.old_variant + "/") and k.endswith("tig-runtime")}
    news = {v for k, v in out["binaries"].items() if k.startswith(args.new_variant + "/") and k.endswith("tig-runtime")}
    if olds & news:
        sys.exit("PROVENANCE: an old and a new tig-runtime binary are byte-identical")
    return out


def print_provenance(pv):
    print("\nPROVENANCE (asserted)")
    print("old tree HEAD %s (expected %s)" % (pv["old_tree_head_now"], OLD_HEAD))
    print("new tree HEAD %s" % pv["new_tree_head_now"])
    seen = {}
    for k, b in sorted(pv["builds"].items()):
        seen.setdefault((b["head"], b["cudarc"], b["dirty"]), []).append(k)
    for (h, c, d), ks in seen.items():
        print("builds %s: head %s cudarc %s dirty-source %s" % (", ".join(ks), h[:8], c, d))
    for k, v in sorted(pv["binaries"].items()):
        print("sha256 %s %s" % (v, k))


def cmd_compare(args):
    global RUN_TIMEOUT
    RUN_TIMEOUT = args.run_timeout
    start_containers()
    upstream = args.upstream
    cands = candidates(upstream, 1000 if args.use_chosen else args.max_tarballs)
    chosen_path = os.path.join(WORK, "chosen.json")
    chosen = json.load(open(chosen_path)) if os.path.exists(chosen_path) else {}
    names = args.challenges or [c[1] for c in CHALLENGES]
    prov_info = provenance(args, names)
    print_provenance(prov_info)
    rows_out = []
    summary = {}

    def one(name):
        cid, _, track, needs_ptx = BY_NAME[name]
        if args.use_chosen:
            tiers = [chosen[name]["fuel"]]
            order = [r for r in cands[name] if r[1] == chosen[name]["alg"]]
        else:
            tiers = [None if t == "default" else int(t) for t in args.fuel_tiers.split(",")]
            order = cands[name]
        qualified = None
        rows = []
        for fuel in tiers:
            for rank, row in enumerate(order):
                so, ptx = extract(upstream, name, row)
                if needs_ptx and ptx is None:
                    log("%s %s: no ptx in tarball" % (name, row[1]))
                    continue
                attempt = []
                for nonce in NONCES:
                    o = run_variant(args.old_variant, cid, name, track, needs_ptx, so, ptx, nonce, args.tag, fuel)
                    n = run_variant(args.new_variant, cid, name, track, needs_ptx, so, ptx, nonce, args.tag, fuel)
                    verdict = compare_rows(o, n)
                    if verdict == "DIFFERENT" and args.old_variant == "old":
                        # Is the old binary even deterministic on this input? Run it a second time.
                        o2 = run_variant(args.old_variant, cid, name, track, needs_ptx, so, ptx, nonce,
                                         args.tag, fuel, rep=1)
                        if compare_rows(o, o2) == "DIFFERENT":
                            verdict = "NONDETERMINISTIC"
                    attempt.append({"id": cid, "name": name, "nonce": nonce, "alg": row[1], "fuel": fuel,
                                    "old": o, "new": n, "verdict": verdict, "diff": diff_fields(o, n)})
                    log("%s %s fuel=%s nonce %d: rt %s/%s vf %s/%s %s" % (
                        cid, row[1], fuel, nonce, o["rt_rc"], n["rt_rc"], o["vf_rc"], n["vf_rc"], verdict))
                    if 137 in (o["rt_rc"], n["rt_rc"]) or verdict == "NONDETERMINISTIC":
                        break  # killed by --run-timeout, or not reproducible: tarball cannot qualify
                # All three nonces must have been compared (a kill or nondeterminism breaks the loop
                # early), none killed, and at least one nonce exits 0 under both binaries.
                ok = (len(attempt) == len(NONCES)
                      and not any(137 in (a["old"]["rt_rc"], a["new"]["rt_rc"]) for a in attempt)
                      and any(a["old"]["rt_rc"] == 0 and a["new"]["rt_rc"] == 0 for a in attempt)
                      and all(a["verdict"] != "NONDETERMINISTIC" for a in attempt))
                rows.extend(dict(a, tarball_rank=rank, qualifies=ok) for a in attempt)
                if ok:
                    qualified = {"alg": row[1], "fuel": fuel}
                    break
            if qualified:
                break
        return name, rows, qualified

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for name, rows, qualified in ex.map(one, names):
            rows_out.extend(rows)
            summary[name] = qualified
            if not args.use_chosen and qualified:
                chosen[name] = qualified
    merged = json.load(open(chosen_path)) if os.path.exists(chosen_path) else {}
    merged.update({k: v for k, v in chosen.items() if k in names})
    json.dump(merged, open(chosen_path, "w"), indent=1)
    os.makedirs(RESULTS, exist_ok=True)
    rp = os.path.join(RESULTS, args.tag + ".json")
    json.dump({"provenance": prov_info, "rows": rows_out, "qualified": summary}, open(rp, "w"), indent=1)
    print_table(rows_out, summary, args)
    log("results: " + rp)
    final = [r for r in rows_out if summary.get(r["name"])
             and (r["alg"], r["fuel"]) == (summary[r["name"]]["alg"], summary[r["name"]]["fuel"])]
    unqualified = [n for n in names if not summary.get(n)]
    bad = [r for r in final if r["verdict"] != "IDENTICAL"]
    return 0 if not bad and not unqualified else 1


def print_table(rows, summary, args):
    print("\n| challenge | nonce | tarball | fuel | old rt | new rt | old vf | new vf | verdict |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        o, n = r["old"], r["new"]

        def vf(x):
            if x["vf_rc"] is None:
                return "no output"
            return "rc=%s %s" % (x["vf_rc"], (x["vf_stdout"] or x["vf_stderr"] or "").strip().replace("\n", " ")[:60])

        q = summary.get(r["name"])
        mark = "" if q and (r["alg"], r["fuel"]) == (q["alg"], q["fuel"]) else " (not chosen)"
        print("| %s %s | %d | %s%s | %s | %s | %s | %s | %s | %s |" % (
            r["id"], r["name"], r["nonce"], r["alg"], mark, r["fuel"] or "default", o["rt_rc"], n["rt_rc"],
            vf(o), vf(n), r["verdict"] + (" (" + ", ".join(r["diff"]) + ")" if r.get("diff") else "")))
    for name, q in summary.items():
        if not q:
            print("NO TARBALL QUALIFIES for " + name)


def cmd_all(args):
    rc = cmd_build(argparse.Namespace(which="old,new", variant=None, challenges=args.challenges))
    if rc != 0:
        return rc
    return cmd_compare(args)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(s):
        s.add_argument("--challenges", nargs="*", help="challenge names (default all eight)")

    def cmp_args(s):
        s.add_argument("--upstream", default="refs/regress/upstream")
        s.add_argument("--old-variant", default="old")
        s.add_argument("--new-variant", default="new")
        s.add_argument("--expect-new-head", help="abort unless the new tree's HEAD is this commit")
        s.add_argument("--use-chosen", action="store_true")
        s.add_argument("--tag", default="clean")
        s.add_argument("--fuel-tiers", default="default,100000000000",
                       help="comma list; 'default' omits --fuel. Each tier tries up to 3 tarballs")
        s.add_argument("--max-tarballs", type=int, default=MAX_TARBALLS,
                       help="tarballs tried per challenge and fuel tier (audit limit: 3)")
        s.add_argument("--run-timeout", type=int, default=RUN_TIMEOUT,
                       help="seconds per runtime or verifier run before SIGKILL (rc 137)")
        s.add_argument("--jobs", type=int, default=4, help="challenges compared in parallel")

    b = sub.add_parser("build")
    common(b)
    b.add_argument("--which", default="old,new")
    b.add_argument("--variant", help="directory name for the new binaries (e.g. new-mut1)")
    c = sub.add_parser("compare")
    common(c)
    cmp_args(c)
    a = sub.add_parser("all")
    common(a)
    cmp_args(a)
    sub.add_parser("cleanup")
    args = p.parse_args()
    if args.cmd == "cleanup":
        cleanup()
        return 0
    return {"build": cmd_build, "compare": cmd_compare, "all": cmd_all}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
