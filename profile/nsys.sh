#!/usr/bin/env bash
# Nsight Systems traces of InstantGR, keeping only the .nsys-rep files.
#
#   profile/nsys.sh [options] <case> [<case> ...]
#
# Builds a profiling binary (NVTX ranges, -lineinfo, -DPROFILING) from a source folder, runs each
# case (a benchmark name in benchmarks/) under nsys and writes
#   output/<case>_<label>_<date>_<time>.nsys-rep
# Nothing else is kept: the routing result goes to a temporary file that is deleted after the run,
# and no .sqlite or tables are exported. Open the .nsys-rep in the Nsight Systems GUI, or run
# profile/breakdown.py on it (that writes its .sqlite to profile/results/sqlite/).
#
# Options:
#   --src DIR     source folder to build, relative to the repo or absolute (default: src_opt)
#   --label TEXT  name in the file name (default: the source folder's name, plus "+omp" with OPENMP=1)
#   --outdir DIR  where the .nsys-rep files go (default: output/)
#
# Environment: GPU=1 (nvidia-smi index), ARCH=sm_86 (default: that GPU's), OPENMP=1 (build with
# -fopenmp; the README build has no OpenMP), NSYS=/path/to/nsys (default: newest working install),
# UMFAULTS=1 (default: record every CPU and GPU page fault on __managed__ memory, shown as Unified
# Memory rows in the GUI; recording them slows the run, so compare times only between traces with
# the same setting. UMFAULTS=0 turns it off and adds "+noum" to the label).
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SRC=src_opt LABEL="" OUTDIR=$ROOT/output
CASES=()
while [ $# -gt 0 ]; do
    case $1 in
        --src) SRC=$2; shift 2 ;;
        --label) LABEL=$2; shift 2 ;;
        --outdir) OUTDIR=$2; shift 2 ;;
        -h|--help) sed -n '2,/^set -euo pipefail/{/^#/p}' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        -*) echo "unknown option $1" >&2; exit 2 ;;
        *) CASES+=("$1"); shift ;;
    esac
done
[ ${#CASES[@]} -gt 0 ] || { echo "usage: profile/nsys.sh [--src DIR] [--label TEXT] <case> ...  (-h for help)" >&2; exit 2; }

die() { echo "error: $*" >&2; exit 1; }
case $SRC in /*) ;; *) SRC=$ROOT/$SRC ;; esac
[ -f "$SRC/main.cpp" ] || die "no main.cpp in $SRC"
SRC=$(cd "$SRC" && pwd)
NAME=$(basename "$SRC")
OMP=$([ "${OPENMP:-0}" = 1 ] && echo 1 || echo 0)
case ${UMFAULTS:-1} in 1) UM=true ;; 0) UM=false ;; *) die "UMFAULTS must be 0 or 1" ;; esac
[ -n "$LABEL" ] || LABEL=$NAME$([ "$OMP" = 1 ] && echo +omp || true)$([ "$UM" = false ] && echo +noum || true)

GPU=${GPU:-1}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU

# nsys: /usr/local/cuda/bin/nsys on this machine is a stub that only prints an error.
NSYS=${NSYS:-}
if [ -z "$NSYS" ]; then
    for cand in $(ls -d /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | sort -V -r) $(command -v nsys || true); do
        if "$cand" --version >/dev/null 2>&1; then NSYS=$cand; break; fi
    done
fi
[ -n "$NSYS" ] || die "no working nsys found; set NSYS=/path/to/nsys"

# ---- binary: rebuilt when a file in the source folder is newer or the flags change ----------
arch=${ARCH:-}
if [ -z "$arch" ]; then
    cc=$(nvidia-smi -i "$GPU" --query-gpu=compute_cap --format=csv,noheader) || die "cannot query GPU $GPU"
    cc=${cc// /}; arch=sm_${cc/./}
fi
flags=(-std=c++17 -x cu -O3 -arch="$arch" -lineinfo -DPROFILING -ldl)
[ "$OMP" = 1 ] && flags+=(-Xcompiler -fopenmp -lgomp)
BIN=$ROOT/profile/build/InstantGR_prof_$NAME$([ "$OMP" = 1 ] && echo _omp || true)
mkdir -p "$ROOT/profile/build"
if [ ! -x "$BIN" ] || [ "$(cat "$BIN.flags" 2>/dev/null)" != "${flags[*]}" ] \
   || [ -n "$(find "$SRC" -newer "$BIN" -type f | head -1)" ]; then
    echo "[build] $NAME: nvcc main.cpp ${flags[*]} -> $BIN"
    (cd "$SRC" && nvcc main.cpp -o "$BIN" "${flags[@]}")
    echo "${flags[*]}" > "$BIN.flags"
fi

others=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader 2>/dev/null || true)
[ -z "$others" ] || echo "warning: GPU $GPU is running other processes ($others); timings will be noisy" >&2

# ---- runs -----------------------------------------------------------------------------------
mkdir -p "$OUTDIR"
OUTDIR=$(cd "$OUTDIR" && pwd)
# Routing results are 0.1-1 GB. They go to the same NFS disk as in profile.sh and bench.sh, so
# output_nets costs the same as in those traces, and are deleted after each run.
TMP=$(mktemp -d "$ROOT/profile/results/nsys_tmp.XXXXXX" 2>/dev/null || { mkdir -p "$ROOT/profile/results"; mktemp -d "$ROOT/profile/results/nsys_tmp.XXXXXX"; })
trap 'rm -rf "$TMP"' EXIT
for CASE in "${CASES[@]}"; do
    CAP=$ROOT/benchmarks/$CASE.cap NET=$ROOT/benchmarks/$CASE.net
    [ -f "$CAP" ] && [ -f "$NET" ] || die "benchmark $CASE not found in benchmarks/"
    REP=$OUTDIR/${CASE}_${LABEL}_$(date +%Y%m%d_%H%M%S)
    echo "[nsys] $CASE  src=$NAME  GPU=$GPU  UMFAULTS=$([ "$UM" = true ] && echo 1 || echo 0)  load $(cut -d' ' -f1 /proc/loadavg)  -> $REP.nsys-rep"
    # The program reads POWV9.dat/POST9.dat from run/; main() reads argv[2], argv[4] and argv[6].
    (cd "$ROOT/run" && "$NSYS" profile --output "$REP" --force-overwrite true \
        --trace cuda,nvtx,osrt --cuda-memory-usage true --sample process-tree \
        --cuda-um-cpu-page-faults=$UM --cuda-um-gpu-page-faults=$UM \
        "$BIN" -cap "$CAP" -net "$NET" -out "$TMP/$CASE.out") > "$TMP/log" 2>&1 \
        || { tail -n 30 "$TMP/log" >&2; die "nsys run of $CASE failed"; }
    rm -f "$TMP/$CASE.out"
    [ -f "$REP.nsys-rep" ] || { tail -n 30 "$TMP/log" >&2; die "nsys wrote no report for $CASE"; }
    grep -A6 "Procedure" "$TMP/log" | sed -n '3,6p' | sed 's/^/    /'
    echo "    -> $(du -h "$REP.nsys-rep" | cut -f1)  $REP.nsys-rep"
done
