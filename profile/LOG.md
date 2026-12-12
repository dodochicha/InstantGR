# InstantGR benchmark log

Written by profile/bench.sh. Times are medians of the runs, in seconds, from the program's own table; wall and peak RSS from /usr/bin/time. check = evaluator score vs profile/golden/<case>.txt (open/incompleted nets equal, total cost within TOL, default 5e-5 relative; the router is not deterministic). spread = (max - min) / median of total cost over the runs.

| date | label | case | runs | input | Lshape | DAG | total | wall | peak RSS GB | total cost | spread | check | load |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-11 17:13 | baseline | nvdla_rank | 3 | 0.74 | 4.46 | 4.54 | 11.09 | 11.36 | 0.8 | 43047181.6188 | 4.2e-06 | GOLDEN SAVED | 106 |
| 2026-12-11 17:17 | baseline | bsg_chip_rank | 3 | 2.63 | 21.36 | 6.23 | 32.70 | 33.19 | 2.0 | 109844052.9873 | 1.6e-07 | GOLDEN SAVED | 110 |
| 2026-12-11 17:33 | baseline | mempool_group_rank | 3 | 9.34 | 64.57 | 74.34 | 155.29 | 156.53 | 7.5 | 382642055.4538 | 1.4e-07 | GOLDEN SAVED | 114 |
| 2026-12-11 17:34 | baseline | mempool_tile_rank | 3 | 0.34 | 3.49 | 8.44 | 12.93 | 13.56 | 0.5 | 13774788.6366 | 1.8e-08 | PASS | 114 |
| 2026-12-11 20:59 | src_opt (no sync at detour line 610) | nvdla_rank | 3 | 0.76 | 5.58 | 6.27 | 13.72 | 14.06 | 0.8 | 43047170.0993 | 3.2e-06 | PASS | 114 |
| 2026-12-13 00:50 | src_opt (no sync + ReadMostly managed globals + __device__ counters), GPU 4 | mempool_tile_rank | 1 | 0.33 | 3.22 | 2.86 | 7.24 | 7.62 | 0.5 | 13774788.8810 | 0.0e+00 | PASS | 134 |
| 2026-12-13 00:51 | src_opt (no sync + ReadMostly managed globals + __device__ counters), GPU 4 | nvdla_rank | 1 | 0.96 | 4.98 | 4.86 | 11.70 | 11.97 | 0.8 | 43046970.6309 | 0.0e+00 | PASS | 134 |
