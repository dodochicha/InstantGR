# InstantGR: Profiling and Memory Optimization

A fork of [InstantGR](https://shijulin.github.io/files/1239_Final_Manuscript.pdf) (Shiju Lin et al., ICCAD 2024), a CUDA global router, profiled with Nsight Systems and optimized to remove CPU–GPU unified-memory page thrashing.

**Result** (RTX 3090): 1.2–1.6× faster end-to-end, 98% less GPU page-fault stall time, same routing quality.

- `src/` original code with NVTX ranges · `src_opt/` optimized version (build it the same way as `src/`) · `profile/` Nsight Systems and A/B benchmark scripts
- Changes in `src_opt/`: GPU-written counters moved to `__device__` memory; read-only `__managed__` globals marked `cudaMemAdvise(ReadMostly)`; route buffer moved to device memory and copied to the host for output
- Reproduce: `profile/ab.sh src src_opt` (alternating runs, each checked against `profile/golden/`)

## Compile
```bash
cd src
nvcc main.cpp -o ../run/InstantGR -std=c++17 -x cu -O3 -arch=sm_80
```
You may want to change `-arch=sm_80` according to your GPU. For example, if you are running InstantGR on NVIDIA RTX 3090, you need to change it to `-arch=sm_86`.

## Run
```bash
cd run
./InstantGR -cap <cap_file_path> -net <net_file_path> -out <output_path>
```
Example:
```bash
./InstantGR -cap ../benchmarks/mempool_tile_rank.cap -net ../benchmarks/mempool_tile_rank.net -out mempool_tile_rank.out
```

## Evaluate
```bash
cd run
g++ -o evaluator evaluator.cpp -O3 -std=c++17 #compile the evaluator
./evaluator <cap_file_path> <net_file_path> <output_path> # run the evaluator
```
Example:
```bash
./evaluator ../benchmarks/mempool_tile_rank.cap ../benchmarks/mempool_tile_rank.net mempool_tile_rank.out
```

## Benchmarks

The ISPD2024 benchmarks can be downloaded [here](https://drive.google.com/drive/folders/1bon65UEAx8cjSvVhYJ-lgC8QMDX0fvUm).
We provide a small case `mempool_tile_rank` in the folder `benchmarks` for simple testing.

## Contact
[Shiju Lin](https://shijulin.github.io/) (email: sjlin@cse.cuhk.edu.hk)

## License
BSD 3-Clause License
