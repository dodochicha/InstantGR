#!/usr/bin/env bash
# A/B test: is version B faster than version A, and does it still route correctly?
#
#   profile/ab.sh [options] <A> <B>
#
# A and B can each be:
#   a git ref      HEAD, a commit hash, a branch or tag (its src/ is extracted with git archive)
#   WORK           the current working tree's src/
#   a directory    containing main.cpp
#
# Options:
#   --case CASE       benchmark in benchmarks/ (default mempool_tile_rank)
#   -n ROUNDS         rounds (default 4). Each round runs A and B once; the order alternates
#                     (AB, BA, AB, ...) so slow drift in machine load hits both sides equally.
#   --flags-a "..."   extra nvcc flags for A only, e.g. "-Xcompiler -fopenmp -lgomp"
#   --flags-b "..."   extra nvcc flags for B only
#   --bin-a PATH      use an existing binary for A instead of building (same for --bin-b)
#
# Environment: GPU=1, ARCH (default: that GPU's), TOL (see bench.sh).
# Every run goes through profile/bench.sh (-n 1, outputs deleted after scoring), so each run is
# scored and checked against profile/golden/<case>.txt. Results: profile/results/ab/<date>_<time>/.
#
# Example: does OpenMP help FLUTE?
#   profile/ab.sh --flags-b "-Xcompiler -fopenmp -lgomp" WORK WORK
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CASE=mempool_tile_rank ROUNDS=4 FLAGS_A="" FLAGS_B="" BIN_A="" BIN_B=""
SIDES=()
while [ $# -gt 0 ]; do
    case $1 in
        --case) CASE=$2; shift 2 ;;
        -n) ROUNDS=$2; shift 2 ;;
        --flags-a) FLAGS_A=$2; shift 2 ;;
        --flags-b) FLAGS_B=$2; shift 2 ;;
        --bin-a) BIN_A=$2; shift 2 ;;
        --bin-b) BIN_B=$2; shift 2 ;;
        -h|--help) sed -n '2,/^set -euo pipefail/{/^#/p}' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        -*) echo "unknown option $1" >&2; exit 2 ;;
        *) SIDES+=("$1"); shift ;;
    esac
done
[ ${#SIDES[@]} = 2 ] || { echo "usage: profile/ab.sh [options] <A> <B>  (-h for help)" >&2; exit 2; }
die() { echo "error: $*" >&2; exit 1; }

GPU=${GPU:-1}
OUT=$ROOT/profile/results/ab/$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT"

arch=${ARCH:-}
if [ -z "$arch" ]; then
    cc=$(nvidia-smi -i "$GPU" --query-gpu=compute_cap --format=csv,noheader) || die "cannot query GPU $GPU"
    cc=${cc// /}; arch=sm_${cc/./}
fi

# source directory for a side: git ref -> extracted copy, WORK -> src/, directory -> itself
src_of() {
    local spec=$1 name=$2
    if [ "$spec" = WORK ]; then echo "$ROOT/src"
    elif [ -f "$spec/main.cpp" ]; then (cd "$spec" && pwd)
    elif git -C "$ROOT" rev-parse --verify --quiet "$spec^{commit}" >/dev/null; then
        mkdir -p "$OUT/src_$name"
        git -C "$ROOT" archive "$spec" src | tar -x -C "$OUT/src_$name"
        echo "$OUT/src_$name/src"
    else die "'$spec' is not WORK, a directory with main.cpp, or a git ref"; fi
}

build() {  # build <name> <srcdir> <extra flags>
    local name=$1 src=$2 extra=$3
    echo "[build] $name: $src  (nvcc -O3 -arch=$arch $extra)"
    # shellcheck disable=SC2086
    (cd "$src" && nvcc main.cpp -o "$OUT/bin_$name" -std=c++17 -x cu -O3 -arch="$arch" $extra) > "$OUT/build_$name.log" 2>&1 \
        || { tail -20 "$OUT/build_$name.log"; die "build of $name failed"; }
}

if [ -z "$BIN_A" ]; then build A "$(src_of "${SIDES[0]}" A)" "$FLAGS_A" & fi
if [ -z "$BIN_B" ]; then build B "$(src_of "${SIDES[1]}" B)" "$FLAGS_B" & fi
wait
BIN_A=${BIN_A:-$OUT/bin_A} BIN_B=${BIN_B:-$OUT/bin_B}
[ -x "$BIN_A" ] && [ -x "$BIN_B" ] || die "missing binary"
printf 'A = %s %s\nB = %s %s\ncase = %s, rounds = %s, GPU = %s\n' "${SIDES[0]}" "$FLAGS_A" "${SIDES[1]}" "$FLAGS_B" "$CASE" "$ROUNDS" "$GPU" \
    | tee "$OUT/setup.txt"

for r in $(seq 1 "$ROUNDS"); do
    if [ $((r % 2)) = 1 ]; then order="A B"; else order="B A"; fi
    for side in $order; do
        bin=$BIN_A; [ "$side" = B ] && bin=$BIN_B
        GPU=$GPU "$ROOT/profile/bench.sh" --bin "$bin" --label "$side" -n 1 --no-log --no-out \
            --outdir "$OUT/${side}_r$r" "$CASE" | grep -E '^\[(PASS|FAIL|NO GOLDEN)|^  FAIL' | sed "s/^/round $r /" || true
    done
done

python3 -I - "$OUT" "$ROUNDS" <<'EOF' | tee "$OUT/report.txt"
import json, statistics, sys
out, rounds = sys.argv[1], int(sys.argv[2])
keys = ("input", "Lshape Route", "DAG Route", "total", "wall")
data = {"A": [], "B": []}
for side in data:
    for r in range(1, rounds + 1):
        try: s = json.load(open(f"{out}/{side}_r{r}/summary.json"))
        except FileNotFoundError: continue
        run = s["runs"][0]
        data[side].append(dict({k: run[k] for k in keys}, cost=float(run["score"]["total_cost"]), check=s["check"]))
print(open(f"{out}/setup.txt").read().rstrip())
print(f"\n{'seconds (median)':<16}{'A':>9}{'B':>9}{'B - A':>9}{'B/A':>8}   A runs .. / B runs ..")
for k in keys:
    a = [x[k] for x in data["A"] if x[k] is not None]; b = [x[k] for x in data["B"] if x[k] is not None]
    if not a or not b: continue
    ma, mb = statistics.median(a), statistics.median(b)
    print(f"{k:<16}{ma:9.2f}{mb:9.2f}{mb - ma:+9.2f}{mb / ma:8.3f}   {min(a):.2f}-{max(a):.2f} / {min(b):.2f}-{max(b):.2f}")
for side in data:
    costs = [x["cost"] for x in data[side]]
    checks = sorted(set(x["check"] for x in data[side]))
    if costs: print(f"{side}: total cost median {statistics.median(costs):.4f}, range {min(costs):.4f} .. {max(costs):.4f}, check {'/'.join(checks)}")
print("\nThis machine is shared and busy: treat differences that sit inside both ranges as noise.")
EOF
echo "[ab] results in $OUT"
