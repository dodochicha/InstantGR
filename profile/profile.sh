#!/usr/bin/env bash
# Profiling helper for InstantGR.
#
#   profile/profile.sh build [case]   compile run/InstantGR_prof (-O3 -lineinfo, NVTX ranges + trace flush on)
#   profile/profile.sh time  [case]   one plain run: the program's own runtime table + /usr/bin/time -v
#   profile/profile.sh nsys  [case]   Nsight Systems timeline (.nsys-rep) + summary tables (CSV)
#   profile/profile.sh ncu   [case]   Nsight Compute metrics for selected kernels (needs GPU counter access)
#   profile/profile.sh ui             open the newest .nsys-rep in the Nsight Systems window (needs X11 forwarding)
#   profile/profile.sh all   [case]   build, then time, then nsys
#
# [case] is a benchmark name in benchmarks/ (default: mempool_tile_rank), or set CAP=... NET=...
# Results go to profile/results/<case>_<date>_<time>*.
#
# Environment overrides:
#   GPU=1               GPU index as nvidia-smi numbers it (default 1)
#   ARCH=sm_86          compile target (default: compute capability of that GPU)
#   OPENMP=1            also compile with OpenMP; the README build does not, so the
#                       "#pragma omp parallel for" around FLUTE in Lshape_route.hpp runs on one thread
#   NSYS=/path/nsys     NCU=/path/ncu     (default: newest working install under /opt/nvidia)
#   KERNELS='regex:...' NCU_SET=detailed  NCU_SKIP=0  NCU_COUNT=10   (ncu only)
#   FORCE=1             run ncu even if GPU counters look restricted to root
#   REPORT=path.nsys-rep  report for "ui" (default: newest in profile/results)
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CMD=${1:-help}
CASE=${2:-mempool_tile_rank}
CAP=${CAP:-$ROOT/benchmarks/$CASE.cap}
NET=${NET:-$ROOT/benchmarks/$CASE.net}
GPU=${GPU:-1}
BIN=${BIN:-$ROOT/run/InstantGR_prof}
OUT_DIR=${OUT_DIR:-$ROOT/profile/results}
OUT_FILE=$OUT_DIR/$CASE.out          # routing result, overwritten by every run
PREFIX=$OUT_DIR/${CASE}_$(date +%Y%m%d_%H%M%S)

# Make CUDA number the GPUs the same way nvidia-smi does, then expose only the chosen one.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=$GPU

die() { echo "error: $*" >&2; exit 1; }

# Newest install matching the glob, else the one on PATH; it must actually run
# (/usr/local/cuda/bin/nsys on this machine is a stub that only prints an error).
find_tool() {
    local name=$1 pattern=$2 cand
    for cand in $(ls -d $pattern 2>/dev/null | sort -V -r) $(command -v "$name" || true); do
        if "$cand" --version >/dev/null 2>&1; then echo "$cand"; return 0; fi
    done
    return 1
}

check_inputs() {
    [ -f "$CAP" ] || die "cap file not found: $CAP"
    [ -f "$NET" ] || die "net file not found: $NET"
    [ -x "$BIN" ] || die "$BIN is not built yet; run: profile/profile.sh build"
    mkdir -p "$OUT_DIR"
    local others
    others=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader 2>/dev/null || true)
    [ -z "$others" ] || echo "warning: GPU $GPU is already running other processes ($others); timings will be noisy" >&2
}

# The program reads POWV9.dat/POST9.dat from the working directory, so it runs inside run/.
# Arguments must stay in this order: main() reads argv[2], argv[4] and argv[6].
run_in_rundir() { (cd "$ROOT/run" && "$@" "$BIN" -cap "$CAP" -net "$NET" -out "$OUT_FILE"); }

cmd_build() {
    local arch=${ARCH:-}
    if [ -z "$arch" ]; then
        local cc
        cc=$(nvidia-smi -i "$GPU" --query-gpu=compute_cap --format=csv,noheader) || die "cannot query GPU $GPU"
        cc=${cc// /}
        arch=sm_${cc/./}
    fi
    local flags=(-std=c++17 -x cu -O3 -arch="$arch" -lineinfo -DPROFILING)
    local libs=(-ldl)
    if [ "${OPENMP:-0}" = 1 ]; then flags+=(-Xcompiler -fopenmp); libs+=(-lgomp); fi
    echo "[build] nvcc main.cpp ${flags[*]} ${libs[*]} -> $BIN"
    (cd "$ROOT/src" && nvcc main.cpp -o "$BIN" "${flags[@]}" "${libs[@]}")
}

cmd_time() {
    check_inputs
    local log=${PREFIX}_time.log
    echo "[time] $CASE on GPU $GPU -> $log"
    run_in_rundir /usr/bin/time -v 2>&1 | tee "$log"
}

cmd_nsys() {
    check_inputs
    local nsys=${NSYS:-}
    [ -n "$nsys" ] || nsys=$(find_tool nsys '/opt/nvidia/nsight-systems/*/bin/nsys') || die "no working nsys found; set NSYS=/path/to/nsys"
    echo "[nsys] $("$nsys" --version) -> $PREFIX.nsys-rep"
    run_in_rundir "$nsys" profile --output "$PREFIX" --force-overwrite true \
        --trace cuda,nvtx,osrt --cuda-memory-usage true --sample process-tree 2>&1 | tee "${PREFIX}_nsys.log"

    # One CSV per table, e.g. <prefix>_cuda_gpu_kern_sum.csv
    "$nsys" stats --force-export true --format csv --output "$PREFIX" \
        --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum,cuda_api_sum,nvtx_sum,nvtx_gpu_proj_sum,osrt_sum \
        "$PREFIX.nsys-rep" >/dev/null
    "$nsys" stats --format column --report nvtx_sum,nvtx_gpu_proj_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum \
        "$PREFIX.sqlite" 2>/dev/null | grep -v '^Processing \[' | tee "${PREFIX}_summary.txt"
    echo
    echo "[nsys] tables: ${PREFIX}_*.csv   summary: ${PREFIX}_summary.txt"
    echo "[nsys] timeline: profile/profile.sh ui   (needs X11 forwarding; or copy the .nsys-rep to a PC with Nsight Systems)"
}

cmd_ui() {
    local rep=${REPORT:-$(ls -t "$OUT_DIR"/*.nsys-rep 2>/dev/null | head -1)}
    [ -n "$rep" ] && [ -f "$rep" ] || die "no .nsys-rep found in $OUT_DIR; run: profile/profile.sh nsys"
    local nsys=${NSYS:-}
    [ -n "$nsys" ] || nsys=$(find_tool nsys '/opt/nvidia/nsight-systems/*/bin/nsys') || die "no working nsys found; set NSYS=/path/to/nsys"
    local hint="connect with X11 forwarding (ssh -Y, or MobaXterm on Windows) and run this again, or copy $rep to your own computer"
    case ${DISPLAY:-} in
        "") die "no DISPLAY in this shell; $hint" ;;
        localhost:*|127.0.0.1:*) ;;                     # SSH X11 forwarding
        *)  # A local display such as :1 may be someone else's VNC desktop; never open windows there.
            local n=${DISPLAY#*:}
            local sock=/tmp/.X11-unix/X${n%%.*} owner=""
            [ -S "$sock" ] && owner=$(stat -c %U "$sock")
            if [ "$owner" != "$(id -un)" ] && [ "${FORCE:-0}" != 1 ]; then
                die "DISPLAY=$DISPLAY is not your display (X server owned by ${owner:-nobody}); $hint"
            fi ;;
    esac
    echo "[ui] opening $rep on $DISPLAY (software rendering over X11 can take a few seconds)"
    nohup "$(dirname "$nsys")/nsys-ui" "$rep" >/dev/null 2>&1 &
}

cmd_ncu() {
    check_inputs
    local ncu=${NCU:-}
    [ -n "$ncu" ] || ncu=$(find_tool ncu '/opt/nvidia/nsight-compute/*/ncu') || die "no working ncu found; set NCU=/path/to/ncu"
    local kernels=${KERNELS:-'regex:Lshape_route_cuda|Lshape_route_node_cuda|get_routing_tree_cuda|compute_presum|commit_via_demand|commit_wire_demand|update_wcost_cuda_ispd24|update_vcost_ispd24'}
    local args=(--target-processes all --kernel-name "$kernels"
                --launch-skip "${NCU_SKIP:-0}" --launch-count "${NCU_COUNT:-10}"
                --set "${NCU_SET:-detailed}" --import-source yes
                --export "${PREFIX}_ncu" --force-overwrite)

    if [ "$(id -u)" != 0 ] && grep -q 'RmProfilingAdminOnly: 1' /proc/driver/nvidia/params 2>/dev/null && [ "${FORCE:-0}" != 1 ]; then
        cat >&2 <<EOF
error: on this machine only root may read GPU performance counters (RmProfilingAdminOnly: 1),
       so ncu cannot collect kernel metrics as $(id -un).
  Options:
    1. Ask an admin to run it with sudo (command below).
    2. Ask an admin to allow all users: put "options nvidia NVreg_RestrictProfilingToAdminUsers=0"
       in a file under /etc/modprobe.d/, then reload the nvidia driver or reboot.
    3. Use the timeline instead, which needs no special permission: profile/profile.sh nsys
  Set FORCE=1 to try anyway.

Command for the admin:
  cd $ROOT/run && sudo env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU $(printf '%q ' "$ncu" "${args[@]}" "$BIN" -cap "$CAP" -net "$NET" -out "$OUT_FILE")
EOF
        exit 2
    fi

    echo "[ncu] $("$ncu" --version | tail -1) -> ${PREFIX}_ncu.ncu-rep"
    run_in_rundir "$ncu" "${args[@]}" 2>&1 | tee "${PREFIX}_ncu.log" || true
    [ -f "${PREFIX}_ncu.ncu-rep" ] || die "ncu produced no report (no permission or no matching kernel); see ${PREFIX}_ncu.log"
    "$ncu" --import "${PREFIX}_ncu.ncu-rep" --page details --csv > "${PREFIX}_ncu_details.csv"
    "$ncu" --import "${PREFIX}_ncu.ncu-rep" --print-summary per-kernel | tee "${PREFIX}_ncu_summary.txt"
}

case $CMD in
    build) cmd_build ;;
    time)  cmd_time ;;
    nsys)  cmd_nsys ;;
    ncu)   cmd_ncu ;;
    ui)    cmd_ui ;;
    all)   cmd_build; cmd_time; cmd_nsys ;;
    *)     sed -n '2,/^set -euo pipefail/{/^#/p}' "$0" | sed 's/^# \{0,1\}//'; [ "$CMD" = help ] || exit 1 ;;
esac
