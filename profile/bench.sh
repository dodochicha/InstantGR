#!/usr/bin/env bash
# Benchmark + regression check for InstantGR.
#
#   profile/bench.sh [options] <case> [<case> ...]
#
# For each case (a benchmark name in benchmarks/): runs the router N times, scores every run with
# run/evaluator, compares the score with profile/golden/<case>.txt (PASS/FAIL), and appends one
# line of medians to profile/LOG.md.
#
# The router is not deterministic: the same binary on the same input gives slightly different
# routes from run to run. So PASS means open and incompleted nets equal the golden values (0) and
# every run's total cost is within TOL (relative, default 5e-5) of the golden median.
# Baseline spreads (max-min)/median, 2026-12-11: mempool_tile 0, nvdla 4.2e-6, bsg_chip 1.6e-7,
# mempool_group 1.4e-7; 5e-5 leaves about 10x headroom over the worst of them.
#
# Options:
#   -n N            runs per case (default 3)
#   --src DIR       build from this source folder, e.g. src_opt (default: src)
#   --bin PATH      use this binary instead of building one (A/B tests, other flags)
#   --label TEXT    name of this version in LOG.md (default: git short hash, "-dirty" if the source
#                   folder has edits, prefixed with the folder's name when it is not src)
#   --save-golden   store the median score of these runs as profile/golden/<case>.txt instead of comparing
#   --keep-out      keep every run's routing output (default: only the last run's; big cases are ~1 GB)
#   --no-out        delete every routing output after scoring (used by ab.sh)
#   --no-log        do not append to profile/LOG.md
#   --outdir DIR    where run logs go (default: profile/results/bench/<case>_<date>_<time>)
#
# Environment: GPU=1 (nvidia-smi index), ARCH=sm_86 (default: that GPU's), OPENMP=1 (build with
# -fopenmp so the FLUTE loop runs on 8 threads), TOL=5e-5 (relative total-cost tolerance).
#
# The default binary is profile/build/InstantGR_bench_<folder>: the README build (no NVTX), rebuilt
# when anything in the source folder is newer or the flags change. The timings come from the program's own table
# (input / Lshape Route / DAG Route / total) plus wall time and peak memory from /usr/bin/time.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
N=3 SRC=src BIN="" LABEL="" SAVE_GOLDEN=0 KEEP_OUT=0 NO_OUT=0 NO_LOG=0 OUTDIR=""
CASES=()
while [ $# -gt 0 ]; do
    case $1 in
        -n) N=$2; shift 2 ;;
        --src) SRC=$2; shift 2 ;;
        --bin) BIN=$2; shift 2 ;;
        --label) LABEL=$2; shift 2 ;;
        --save-golden) SAVE_GOLDEN=1; shift ;;
        --keep-out) KEEP_OUT=1; shift ;;
        --no-out) NO_OUT=1; shift ;;
        --no-log) NO_LOG=1; shift ;;
        --outdir) OUTDIR=$2; shift 2 ;;
        -h|--help) sed -n '2,/^set -euo pipefail/{/^#/p}' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        -*) echo "unknown option $1" >&2; exit 2 ;;
        *) CASES+=("$1"); shift ;;
    esac
done
[ ${#CASES[@]} -gt 0 ] || { echo "usage: profile/bench.sh [options] <case> ...  (-h for help)" >&2; exit 2; }

GPU=${GPU:-1}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU
die() { echo "error: $*" >&2; exit 1; }
case $SRC in /*) ;; *) SRC=$ROOT/$SRC ;; esac
[ -f "$SRC/main.cpp" ] || die "no main.cpp in $SRC"
SRC=$(cd "$SRC" && pwd); SRCNAME=$(basename "$SRC")

# ---- binary ---------------------------------------------------------------------------------
if [ -z "$BIN" ]; then
    arch=${ARCH:-}
    if [ -z "$arch" ]; then
        cc=$(nvidia-smi -i "$GPU" --query-gpu=compute_cap --format=csv,noheader) || die "cannot query GPU $GPU"
        cc=${cc// /}; arch=sm_${cc/./}
    fi
    flags=(-std=c++17 -x cu -O3 -arch="$arch")
    [ "${OPENMP:-0}" = 1 ] && flags+=(-Xcompiler -fopenmp -lgomp)
    BIN=$ROOT/profile/build/InstantGR_bench_$SRCNAME$([ "${OPENMP:-0}" = 1 ] && echo _omp || true)
    mkdir -p "$ROOT/profile/build"
    if [ ! -x "$BIN" ] || [ "$(cat "$BIN.flags" 2>/dev/null)" != "${flags[*]}" ] \
       || [ -n "$(find "$SRC" -newer "$BIN" -type f | head -1)" ]; then
        echo "[build] $SRCNAME: nvcc main.cpp ${flags[*]} -> $BIN"
        (cd "$SRC" && nvcc main.cpp -o "$BIN" "${flags[@]}")
        echo "${flags[*]}" > "$BIN.flags"
    fi
fi
[ -x "$BIN" ] || die "binary not found: $BIN"
BIN=$(cd "$(dirname "$BIN")" && pwd)/$(basename "$BIN")

if [ -z "$LABEL" ]; then
    LABEL=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo nogit)
    [ -n "$(git -C "$ROOT" status --porcelain -- "$SRC" 2>/dev/null)" ] && LABEL+="-dirty"
    [ "$SRCNAME" = src ] || LABEL="$SRCNAME@$LABEL"
    [ "${OPENMP:-0}" = 1 ] && LABEL+="+omp"
fi

EVAL=$ROOT/run/evaluator
if [ ! -x "$EVAL" ]; then
    echo "[build] evaluator"
    g++ -o "$EVAL" "$ROOT/run/evaluator.cpp" -O3 -std=c++17
fi

others=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader 2>/dev/null || true)
[ -z "$others" ] || echo "warning: GPU $GPU is running other processes ($others); timings will be noisy" >&2

# ---- runs -----------------------------------------------------------------------------------
for CASE in "${CASES[@]}"; do
    CAP=$ROOT/benchmarks/$CASE.cap NET=$ROOT/benchmarks/$CASE.net
    [ -f "$CAP" ] && [ -f "$NET" ] || die "benchmark $CASE not found in benchmarks/"
    dir=${OUTDIR:-$ROOT/profile/results/bench/${CASE}_$(date +%Y%m%d_%H%M%S)}
    mkdir -p "$dir"
    echo "[bench] $CASE  label=$LABEL  runs=$N  GPU=$GPU  -> $dir"
    for i in $(seq 1 "$N"); do
        out=$dir/run$i.out
        # the program reads POWV9.dat / POST9.dat from its working directory
        (cd "$ROOT/run" && /usr/bin/time -f "WALL %e MAXRSS_KB %M" "$BIN" -cap "$CAP" -net "$NET" -out "$out") \
            > "$dir/run$i.log" 2>&1 || { tail -20 "$dir/run$i.log"; die "run $i of $CASE failed"; }
        # evaluator's main() returns 1 on success, so judge it by its output instead of its exit code
        "$EVAL" "$CAP" "$NET" "$out" > "$dir/eval$i.log" 2>&1 || true
        grep -q '^total cost' "$dir/eval$i.log" || { tail -20 "$dir/eval$i.log"; die "evaluator failed on run $i"; }
        cat /proc/loadavg | cut -d' ' -f1 > "$dir/load$i.txt"
        if [ "$NO_OUT" = 1 ] || { [ "$KEEP_OUT" = 0 ] && [ "$i" != "$N" ]; }; then rm -f "$out"; fi
        echo "  run $i: $(grep -E '^ *total +[0-9.]+ +[0-9.]+ *$' "$dir/run$i.log" | awk '{print $2" s (program)"}'), $(grep -o 'WALL [0-9.]*' "$dir/run$i.log" | awk '{print $2" s wall"}'), $(grep '^total cost' "$dir/eval$i.log")"
    done

    python3 -I - "$dir" "$N" "$CASE" "$LABEL" "$ROOT" "$SAVE_GOLDEN" "$NO_LOG" "$BIN" <<'EOF'
import datetime, json, os, re, statistics, sys
d, n, case, label, root, save_golden, no_log, binary = sys.argv[1], int(sys.argv[2]), *sys.argv[3:6], sys.argv[6] == "1", sys.argv[7] == "1", sys.argv[8]
STAGES = ("input", "Lshape Route", "DAG Route", "total")
EVAL_KEYS = {"wirelength cost": "wirelength_cost", "via cost": "via_cost", "overflow cost": "overflow_cost",
             "total cost": "total_cost", "Number of open nets :": "open_nets",
             "Number of incompleted nets :": "incompleted_nets"}
runs = []
for i in range(1, n + 1):
    log = open(f"{d}/run{i}.log", errors="replace").read()
    r = {"run": i}
    for st in STAGES:
        m = re.search(rf"^\s*{st}\s+([\d.]+)\s+([\d.]+)\s*$", log, re.M)
        r[st] = float(m.group(1)) if m else None
    m = re.search(r"WALL ([\d.]+) MAXRSS_KB (\d+)", log)
    r["wall"], r["maxrss_gb"] = (float(m.group(1)), int(m.group(2)) / 1e6) if m else (None, None)
    ev = open(f"{d}/eval{i}.log", errors="replace").read()
    r["score"] = {}
    for k, key in EVAL_KEYS.items():
        m = re.search(rf"^{re.escape(k)}\s*(\S+)", ev, re.M)
        if m: r["score"][key] = m.group(1)
    r["load"] = float(open(f"{d}/load{i}.txt").read())
    runs.append(r)

# The router is not deterministic (same binary, same input -> slightly different routes), so the
# check is: open/incompleted nets exactly as golden (0), total cost within a relative tolerance.
tol = float(os.environ.get("TOL", "5e-5"))
costs = [float(r["score"]["total_cost"]) for r in runs]
spread = (max(costs) - min(costs)) / statistics.median(costs)
golden_path = f"{root}/profile/golden/{case}.txt"
if save_golden:
    os.makedirs(os.path.dirname(golden_path), exist_ok=True)
    with open(golden_path, "w") as f:
        f.write(f"# evaluator score of {case}: median of {n} runs, saved {datetime.datetime.now():%Y-%m-%d %H:%M} "
                f"from {label} ({binary})\n# total cost over those runs: min {min(costs)}  max {max(costs)}  "
                f"spread {spread:.2e} of the median\n")
        f.write(f"total_cost {statistics.median(costs)}\n")
        for key in ("open_nets", "incompleted_nets"): f.write(f"{key} {runs[0]['score'].get(key)}\n")
    check = "GOLDEN SAVED"
elif os.path.exists(golden_path):
    golden = dict(l.split()[:2] for l in open(golden_path) if l.strip() and not l.startswith("#"))
    g = float(golden["total_cost"])
    bad = []
    for r in runs:
        rel = (float(r["score"]["total_cost"]) - g) / g
        if abs(rel) > tol: bad.append(f"run {r['run']}: total cost {r['score']['total_cost']} is {rel:+.2e} from golden {g} (tolerance {tol:g})")
        for key in ("open_nets", "incompleted_nets"):
            if r["score"].get(key) != golden.get(key): bad.append(f"run {r['run']}: {key} = {r['score'].get(key)}, golden {golden.get(key)}")
    check = "PASS" if not bad else "FAIL"
    for b in bad[:6]: print("  FAIL " + b)
    print(f"  total cost vs golden: {(statistics.median(costs) - g) / g:+.2e} (median of runs)")
else:
    check = "NO GOLDEN"
print(f"  run-to-run spread of total cost: {spread:.2e} ({min(costs)} .. {max(costs)})")

med = lambda key: statistics.median([r[key] for r in runs if r[key] is not None]) if any(r[key] is not None for r in runs) else float("nan")
summary = {"case": case, "label": label, "binary": binary, "runs": runs, "check": check, "cost_spread": spread,
           "median": {k: med(k) for k in (*STAGES, "wall", "maxrss_gb")}}
json.dump(summary, open(f"{d}/summary.json", "w"), indent=1)
m = summary["median"]
print(f"[{check}] {case} {label}: total {m['total']:.2f} s (input {m['input']:.2f}, Lshape {m['Lshape Route']:.2f}, "
      f"DAG {m['DAG Route']:.2f}), wall {m['wall']:.2f} s, peak RSS {m['maxrss_gb']:.1f} GB, "
      f"total cost {statistics.median(costs):.4f}  (median of {n})")

if not no_log:
    log = f"{root}/profile/LOG.md"
    if not os.path.exists(log):
        with open(log, "w") as f:
            f.write("# InstantGR benchmark log\n\nWritten by profile/bench.sh. Times are medians of the runs, in seconds, "
                    "from the program's own table; wall and peak RSS from /usr/bin/time. check = evaluator score vs "
                    "profile/golden/<case>.txt (open/incompleted nets equal, total cost within TOL, default 5e-5 "
                    "relative; the router is not deterministic). spread = (max - min) / median of total cost over the runs.\n\n"
                    "| date | label | case | runs | input | Lshape | DAG | total | wall | peak RSS GB | total cost | spread | check | load |\n"
                    "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    with open(log, "a") as f:
        f.write(f"| {datetime.datetime.now():%Y-%m-%d %H:%M} | {label} | {case} | {n} | {m['input']:.2f} | "
                f"{m['Lshape Route']:.2f} | {m['DAG Route']:.2f} | {m['total']:.2f} | {m['wall']:.2f} | "
                f"{m['maxrss_gb']:.1f} | {statistics.median(costs):.4f} | {spread:.1e} | {check} | "
                f"{statistics.median(r['load'] for r in runs):.0f} |\n")
sys.exit(0 if check.startswith(("PASS", "GOLDEN", "NO GOLDEN")) else 1)
EOF
done
