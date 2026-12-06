#!/bin/bash
# Task 8 grid. Runs in the dev container. Args: <runtime> <verifier> <libdir> <out.jsonl> <fuel> <nonces> <algos> <tracks...>
set -u
RT=$1; VF=$2; LIB=$3; OUT=$4; FUEL=$5; NONCES=$6; ALGOS=$7; shift 7
W=/data/t8-work; mkdir -p $W
for TR in "$@"; do for N in $NONCES; do for A in $ALGOS; do
  S="{\"algorithm_id\":\"\",\"challenge_id\":\"c009\",\"track_id\":\"$TR\",\"block_id\":\"\",\"player_id\":\"\"}"
  D=$W/run; rm -rf $D; mkdir -p $D
  t0=$(date +%s%N)
  "$RT" "$S" accept $N "$LIB/amd64/$A.so" --ptx "$LIB/ptx/$A.ptx" --fuel $FUEL --output $D > $D/rt.stdout 2> $D/rt.stderr
  rc=$?
  t1=$(date +%s%N)
  vq=""; vrc=-1
  if [ -f $D/$N.json ]; then
    "$VF" "$S" accept $N $D/$N.json --ptx "$LIB/ptx/$A.ptx" > $D/vf.stdout 2> $D/vf.stderr; vrc=$?
  fi
  python3 - "$TR" "$A" "$N" "$FUEL" "$rc" "$(( (t1-t0)/1000 ))" "$vrc" "$D" "$OUT" <<'PY'
import json, sys, os, hashlib
tr, a, n, fuel, rc, wall, vrc, d, out = sys.argv[1:]
rec = dict(track=tr, algo=a, nonce=int(n), fuel_budget=int(fuel), rt_exit=int(rc), wall_us=int(wall), vf_exit=int(vrc))
rec["rt_stderr"] = open(f"{d}/rt.stderr").read().splitlines()
p = f"{d}/{n}.json"
if os.path.exists(p):
    o = json.load(open(p))
    rec["fuel_consumed"] = o["fuel_consumed"]; rec["runtime_signature"] = o["runtime_signature"]
    rec["output_sha256"] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    rec["vf_stdout"] = open(f"{d}/vf.stdout").read().splitlines()
    rec["vf_stderr"] = [l for l in open(f"{d}/vf.stderr").read().splitlines() if not l.startswith("T8META")]
with open(out, "a") as f: f.write(json.dumps(rec) + "\n")
q = [l for l in rec.get("vf_stdout", []) if "quality" in l]
print(tr, a, n, "rc", rc, "wall_s", int(wall)/1e6, q, flush=True)
PY
done; done; done
echo GRID_DONE
