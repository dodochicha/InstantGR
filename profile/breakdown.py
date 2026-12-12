#!/usr/bin/env python3
"""Where did the time go? Runtime breakdown from an Nsight Systems trace of InstantGR.

usage: profile/breakdown.py TRACE [--range NAME ...]

TRACE is a .sqlite export or a .nsys-rep (exported to .sqlite next to it with nsys). Make traces
with `profile/profile.sh nsys`, whose binary has the NVTX ranges (src/profiling.h).

Prints:
  1. the NVTX range tree of the main thread: wall time, share of the parent, and GPU busy time
     (union of kernels/memcpy/memset launched inside the range)
  2. for each --range (default: "GPU batches", "detour batch", "build_cuda_database"; a range
     that occurs many times is summed over all occurrences):
       - the GPU ops and CUDA API calls that take the most time
       - GPU idle time, split by what the main thread was doing when the GPU went idle:
         waiting in a sync call, inside some other CUDA call, or in its own CPU code; or
         "already queued" when the next op was launched in time and the gap is GPU-side overhead.

Caveat seen on this machine: nsys sometimes drops part of the CUDA records while keeping all
NVTX ranges. The script prints record counts first; if they look low, profile again.
"""
import argparse
import bisect
import collections
import glob
import os
import sqlite3
import subprocess
import sys

DEFAULT_RANGES = ("GPU batches", "detour batch", "build_cuda_database")


def to_sqlite(path):
    if path.endswith(".sqlite"):
        return path
    # Exported next to the other analysis files, not next to the report: output/ keeps only .nsys-rep.
    cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "sqlite")
    os.makedirs(cache, exist_ok=True)
    out = os.path.join(cache, os.path.basename(path)[: -len(".nsys-rep")] + ".sqlite")
    if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(path):
        nsys = os.environ.get("NSYS") or next(iter(sorted(glob.glob("/opt/nvidia/nsight-systems/*/bin/nsys"), reverse=True)), "nsys")
        r = subprocess.run([nsys, "export", "--type", "sqlite", "--force-overwrite", "true", "-o", out, path],
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)  # stderr: progress bar
        if r.returncode:
            sys.exit(f"nsys export failed:\n{r.stderr[-2000:]}")
    return out


class Trace:
    def __init__(self, path):
        db = sqlite3.connect(path)
        q = lambda s: db.execute(s).fetchall()
        tables = {r[0] for r in q("select name from sqlite_master where type='table'")}
        S = dict(q("select id, value from StringIds"))
        nv = q("select start, end, coalesce(text, ''), textId, globalTid from NVTX_EVENTS "
               "where eventType=59 and end is not null")
        if not nv:
            sys.exit("no NVTX push/pop ranges in this trace: profile a binary built with -DPROFILING (profile/profile.sh build)")
        nv = [(s, e, t or S.get(tid, "?"), g) for s, e, t, tid, g in nv]
        self.t0 = min(r[0] for r in nv)
        self.main_tid = collections.Counter(r[3] for r in nv).most_common(1)[0][0]
        self.nvtx = sorted([(s, e, t) for s, e, t, g in nv if g == self.main_tid], key=lambda r: (r[0], -r[1]))
        self.other_nvtx = [(s, e, t) for s, e, t, g in nv if g != self.main_tid]

        self.api = []  # (start, end, name, correlationId) on the main thread
        if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables:
            self.api = sorted((s, e, S[n].split("_v")[0], c) for s, e, n, c in
                              q(f"select start, end, nameId, correlationId from CUPTI_ACTIVITY_KIND_RUNTIME "
                                f"where globalTid={self.main_tid}"))
        self.api_starts = [a[0] for a in self.api]
        self.api_by_corr = {a[3]: a for a in self.api}

        self.ops = []  # (start, end, correlationId, label)
        for tbl, col in (("KERNEL", "shortName"), ("MEMCPY", None), ("MEMSET", None)):
            if f"CUPTI_ACTIVITY_KIND_{tbl}" in tables:
                for s, e, c, n in q(f"select start, end, correlationId, {col or 0} from CUPTI_ACTIVITY_KIND_{tbl}"):
                    self.ops.append((s, e, c, S[n] if col else tbl.lower()))
        self.ops.sort()
        counts = collections.Counter(o[3] for o in self.ops)
        print(f"records: {len(self.nvtx)} NVTX ranges (main thread), {len(self.api)} CUDA API calls, "
              f"{sum(v for k, v in counts.items() if k not in ('memcpy', 'memset'))} kernels, "
              f"{counts['memcpy']} memcpy, {counts['memset']} memset")
        if not self.ops:
            print("WARNING: no GPU activity recorded (CUDA trace lost?); GPU columns will be 0")
        elif self.api:
            # quick_exit() can kill the process before Nsight gets the last CUDA records; then the
            # end of the run looks like CPU-only work with an idle GPU (seen 2026-12-11 on nvdla, bsg).
            lost = max(e for s, e, t in self.nvtx) - max(a[1] for a in self.api)
            if lost > 0.5e9:
                print(f"WARNING: the CUDA records stop {lost / 1e9:.2f} s before the last NVTX range ends: the trace "
                      "lost its tail, so GPU busy is too low near the end. Re-profile with a binary built from "
                      "the current src/profiling.h (it exits normally after flushing).")

    def launched_in(self, s0, e0):
        """GPU ops whose launch call started inside [s0, e0)."""
        return [o for o in self.ops if s0 <= self.api_by_corr.get(o[2], (-1,))[0] < e0]

    def api_at(self, t):
        """Name of the main-thread CUDA call in progress at time t, or None (CPU in its own code)."""
        i = bisect.bisect_right(self.api_starts, t) - 1
        for j in range(i, max(i - 50, -1), -1):
            s, e, n, _ = self.api[j]
            if s <= t < e:
                return n
        return None


def union(intervals):
    total, cs, ce = 0, None, None
    for s, e in sorted(intervals):
        if ce is None or s > ce:
            if ce is not None:
                total += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    return total + ((ce - cs) if ce is not None else 0)


ms = lambda ns: f"{ns / 1e6:9.1f}"


def print_tree(tr, s0, e0, indent=0):
    kids = []
    for r in sorted(x for x in tr.nvtx if s0 <= x[0] and x[1] <= e0 and (x[0], x[1]) != (s0, e0)):
        if not any(k[0] <= r[0] and r[1] <= k[1] for k in kids):
            kids.append(r)
    groups, cur = collections.OrderedDict(), s0
    for s, e, t in kids:
        if s - cur > 2e6:
            groups.setdefault(f"(not in any range)#{len(groups)}", []).append((cur, s))
        groups.setdefault(t, []).append((s, e))
        cur = e
    if kids and e0 - cur > 2e6:
        groups.setdefault(f"(not in any range)#{len(groups)}", []).append((cur, e0))
    for name, rs in groups.items():
        wall = sum(e - s for s, e in rs)
        busy = sum(union([(o[0], o[1]) for o in tr.launched_in(s, e)]) for s, e in rs)
        label = name.split("#")[0] + (f"  x{len(rs)}" if len(rs) > 1 else "")
        print(f"{'  ' * indent}{label:<{46 - 2 * indent}}{ms(wall)} ms {100 * wall / (e0 - s0):6.1f}%  GPU busy {ms(busy)} ms")
        if len(rs) == 1 and not name.startswith("(not"):
            print_tree(tr, rs[0][0], rs[0][1], indent + 1)


def range_report(tr, name):
    inst = [(s, e) for s, e, t in tr.nvtx if t == name]
    if not inst:
        print(f"\n== {name}: not in this trace")
        return
    wall = sum(e - s for s, e in inst)
    ops = sorted(o for s, e in inst for o in tr.launched_in(s, e))
    busy = union([(o[0], o[1]) for o in ops])
    print(f"\n== {name}" + (f" (x{len(inst)})" if len(inst) > 1 else "") +
          f": wall {ms(wall).strip()} ms, GPU busy {ms(busy).strip()} ms ({100 * busy / wall:.0f}%)")
    by, cnt = collections.Counter(), collections.Counter()
    for s, e, c, n in ops:
        by[n] += e - s
        cnt[n] += 1
    print("  GPU ops (time, count):")
    for n, v in by.most_common(8):
        print(f"    {n[:40]:<40}{ms(v)} ms  x{cnt[n]}")
    api, apic = collections.Counter(), collections.Counter()
    for s0, e0 in inst:
        for s, e, n, _ in tr.api[bisect.bisect_left(tr.api_starts, s0):bisect.bisect_left(tr.api_starts, e0)]:
            api[n] += e - s
            apic[n] += 1
    print("  CUDA API on the CPU (time, count):")
    for n, v in api.most_common(6):
        print(f"    {n:<40}{ms(v)} ms  x{apic[n]}")
    # GPU idle between consecutive ops of this range, by cause
    idle, nidle = collections.Counter(), collections.Counter()
    for a, b in zip(ops, ops[1:]):
        gap = b[0] - a[1]
        if gap <= 0:
            continue
        launch = tr.api_by_corr[b[2]][0]
        if launch < a[1]:
            why = "already queued (GPU-side gap)"
        else:
            call = tr.api_at(a[1])
            why = f"CPU waiting in {call}" if call else "CPU in its own code"
        idle[why] += gap
        nidle[why] += 1
    total_idle = sum(idle.values())
    span = (ops[-1][1] - ops[0][0]) if ops else 0
    print(f"  GPU idle between its ops: {ms(total_idle).strip()} ms of a {ms(span).strip()} ms span. "
          "What the CPU was doing when the GPU went idle:")
    for why, v in idle.most_common():
        print(f"    {why:<40}{ms(v)} ms  ({nidle[why]} gaps)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--range", action="append", help="NVTX range to break down (repeatable)")
    a = ap.parse_args()
    tr = Trace(to_sqlite(a.trace))
    top_s, top_e = tr.nvtx[0][0], max(r[1] for r in tr.nvtx)
    print(f"\n== NVTX ranges on the main thread ({(top_e - top_s) / 1e9:.2f} s from the first to the last range)")
    print(f"{'range':<46}{'wall':>12}  {'share':>6}  {'GPU busy':>18}")
    print_tree(tr, top_s - 1, top_e + 1)
    if tr.other_nvtx:
        print("\n== ranges on other threads")
        for s, e, t in sorted(tr.other_nvtx):
            print(f"  {t:<44}{ms(e - s)} ms   at {(s - tr.t0) / 1e9:.2f} s")
    for name in a.range or DEFAULT_RANGES:
        range_report(tr, name)


if __name__ == "__main__":
    main()
