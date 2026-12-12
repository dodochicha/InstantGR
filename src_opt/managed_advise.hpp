#pragma once
// Read-mostly advice for the __managed__ globals.
//
// The CUDA runtime packs the __managed__ globals into a few 4 KB pages, 512 bytes apart (8 to a
// page). Without advice a page lives on one side at a time: the host reading L, X, Y or a pointer
// such as net_ids (to pass it to cudaMemcpy or a launch) pulls the whole page to the CPU, and the
// next kernel that reads any variable on it pulls it back while the kernel waits. That happened
// several times per batch. With cudaMemAdviseSetReadMostly the driver keeps a read-only copy on
// both sides, so reads do not fault. A write from either side drops the other copies once, and
// the next read there copies the page again.
//
// That only pays off because these variables are almost never written after setup: the host
// writes them in build_cuda_database and in the cudaMalloc calls at the start of
// Lshape_route_detour_wrap, and no kernel writes them (the counters that kernels add to are
// __device__, see database_cuda.hpp). Writing one later is still correct, only slower.
// The routes array itself is plain device memory (cudaMalloc); only its pointer variable is here.
//
// Include after Lshape_route_detour.hpp (main.cpp does), which declares half of these variables
// and has no include guard, so this header does not include it itself.
#include <cstdio>

inline void advise_managed_read_mostly() {
    // cudaMemAdvise rounds each range out to whole pages, so one call per variable covers its page.
    int failed = 0;
    cudaError_t first_error = cudaSuccess;
    auto advise = [&] (const void *p, size_t size) {
        cudaError_t e = cudaMemAdvise(p, size, cudaMemAdviseSetReadMostly, 0);  // device is ignored for ReadMostly
        if(e != cudaSuccess && failed++ == 0) first_error = e;
    };
#define READ_MOSTLY(v) advise(&(v), sizeof(v))
    // global.h, Lshape_route_detour.hpp (global namespace)
    READ_MOSTLY(of_cost_scale);
    READ_MOSTLY(cost_edges); READ_MOSTLY(best_change); READ_MOSTLY(edge_cnt);
    // database_cuda.hpp (namespace cudb)
    READ_MOSTLY(rip_up_list); READ_MOSTLY(congestion); READ_MOSTLY(congestion_xsum); READ_MOSTLY(congestion_ysum);
    READ_MOSTLY(ROUTE_PER_PIN); READ_MOSTLY(DIR); READ_MOSTLY(L); READ_MOSTLY(X); READ_MOSTLY(Y); READ_MOSTLY(XY);
    READ_MOSTLY(NET_NUM); READ_MOSTLY(PIN_NUM); READ_MOSTLY(x_edge_len); READ_MOSTLY(y_edge_len);
    READ_MOSTLY(pin_acc_num); READ_MOSTLY(pins);
    READ_MOSTLY(unit_length_wire_cost); READ_MOSTLY(unit_via_cost); READ_MOSTLY(unit_length_short_costs); READ_MOSTLY(layer_min_len);
    READ_MOSTLY(vcost); READ_MOSTLY(wcost); READ_MOSTLY(capacity); READ_MOSTLY(demand);
    READ_MOSTLY(is_of_net); READ_MOSTLY(of_edge_sum);
    READ_MOSTLY(routes); READ_MOSTLY(timestamp); READ_MOSTLY(pre_demand);  // the pointer variables, not the arrays
    READ_MOSTLY(last); READ_MOSTLY(all_track_cnt); READ_MOSTLY(idx2track);
    READ_MOSTLY(track_net); READ_MOSTLY(track_pos); READ_MOSTLY(track_xy);
    READ_MOSTLY(presum); READ_MOSTLY(net_ids);
    // Lshape_route_detour.hpp (namespace Lshape_route_detour)
    using namespace Lshape_route_detour;
    READ_MOSTLY(macroBorder); READ_MOSTLY(node_cnt_sum); READ_MOSTLY(nodes); READ_MOSTLY(par_nodes);
    READ_MOSTLY(Lshape_route_detour::from); READ_MOSTLY(layer_range); READ_MOSTLY(child_num); READ_MOSTLY(child_num_sum);
    READ_MOSTLY(in_degree); READ_MOSTLY(currentChildIDX); READ_MOSTLY(par_num); READ_MOSTLY(par_num_sum);
    READ_MOSTLY(locks); READ_MOSTLY(childCosts); READ_MOSTLY(childCosts_road); READ_MOSTLY(best_path);
    READ_MOSTLY(layer_output); READ_MOSTLY(costs); READ_MOSTLY(fixed_layers);
    READ_MOSTLY(node_net_idx); READ_MOSTLY(node_net_idx2); READ_MOSTLY(lock_gpu);
    READ_MOSTLY(node_depth); READ_MOSTLY(net_depth); READ_MOSTLY(batch_depth);
    READ_MOSTLY(depth_node); READ_MOSTLY(depth_node_cnt);
#undef READ_MOSTLY
    if(failed) {
        fprintf(stderr, "warning: cudaMemAdvise(ReadMostly) failed for %d managed globals (%s); they stay migrate-on-access\n",
                failed, cudaGetErrorString(first_error));
        cudaGetLastError();  // clear it so later error checks do not report it
    }
}
