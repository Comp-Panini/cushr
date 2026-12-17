// bench_common.cuh -- shared by host_driver_batched.cu and host_driver_kbest.cu
// for the paper-number runs (results/):
//   * Provenance: GPU name, CUDA runtime/driver version, git commit, stamped
//     into every CSV row so a number can always be traced to what produced it.
//   * MemTracker: peak device memory over the whole run (not just the k-best
//     table, which is all gpu_used_MB ever measured).
//   * median(): --repeat N reports the median of N timed repeats.
//   * make_synthetic(): six synthetic graph families built as an in-memory
//     cushr::Lattice, so the existing --check against the C++ TopKDecoder
//     runs on them unchanged.
//
// Everything here is opt-in: a driver run without the new flags behaves and
// prints exactly as before, apart from the extra trailing CSV columns.
#pragma once

#include "cushr/lattice.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#ifndef GIT_COMMIT
#define GIT_COMMIT "unknown"
#endif

namespace cushr_bench {

struct Provenance {
    std::string gpu = "unknown";
    int runtime = 0;   // e.g. 12040 = 12.4
    int driver  = 0;
    std::string commit = GIT_COMMIT;

    static Provenance query() {
        Provenance p;
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaGetDeviceProperties(&prop, dev) == cudaSuccess)
            p.gpu = prop.name;
        cudaRuntimeGetVersion(&p.runtime);
        cudaDriverGetVersion(&p.driver);
        // CSV-safe: no commas in the GPU name column.
        std::replace(p.gpu.begin(), p.gpu.end(), ',', ' ');
        return p;
    }
    static std::string ver(int v) {
        return std::to_string(v / 1000) + "." + std::to_string((v % 1000) / 10);
    }
    void print() const {
        std::printf("  provenance: gpu=\"%s\" cuda_runtime=%s cuda_driver=%s commit=%s\n",
                    gpu.c_str(), ver(runtime).c_str(), ver(driver).c_str(), commit.c_str());
    }
};

// Peak device memory = (free at program start) - (lowest free ever sampled).
// Call sample() after every allocation that matters. Covers everything this
// process allocates, including the CUDA context's lazily-grown heaps.
struct MemTracker {
    size_t free0 = 0, total = 0, min_free = 0;
    void start() {
        cudaFree(0);   // force context creation so it is not counted as "used"
        cudaMemGetInfo(&free0, &total);
        min_free = free0;
    }
    void sample() {
        size_t f = 0, t = 0;
        if (cudaMemGetInfo(&f, &t) == cudaSuccess) min_free = std::min(min_free, f);
    }
    double peak_MB() const {
        return free0 >= min_free ? (double)(free0 - min_free) / (1024.0 * 1024.0) : 0.0;
    }
};

inline double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// ---------------------------------------------------------------------------
// Synthetic graphs.
//
// Every graph is one "sentence": node 0 of the graph is the super-source,
// the last node is the super-sink, nodes are numbered in topological order
// (every edge goes from a lower to a higher index) and topo_level is the
// longest-path depth from the source, which is what the real lattices carry.
// Every interior node is reachable from the source and reaches the sink, so
// in-degree-0 nodes are exactly the sources (the drivers seed by in-degree).
//
// `n` is the number of interior nodes per graph. The six families:
//   chain   : src -> 1 -> 2 -> ... -> n -> sink. Fan-in 1, depth n. The
//             worst case for launches per node (one node per level).
//   ladder  : layers of width 4, complete bipartite between consecutive
//             layers. Fan-in 4 everywhere, depth n/4.
//   fan     : src -> n parallel nodes -> sink. One level, fan-in n at the
//             sink. Stresses the merge's loop over many parents.
//   skip    : chain where node i also feeds i+2 and i+3. Fan-in 3, depth n,
//             many distinct paths (k-best tables fill to K quickly).
//   lattice : SHR-like. A string of L characters; every span [a,b) with
//             1 <= b-a <= 6 is a candidate word with prob 0.35 (all length-1
//             spans always present, so the graph stays connected); an edge
//             joins u -> v when u ends where v starts. n ~= number of words.
//   random  : random DAG. Node i draws 1-4 parents uniformly from the 8
//             preceding nodes (always including i-1); fan-in 1-4.
// ---------------------------------------------------------------------------
inline bool synthetic_type_ok(const std::string& t) {
    return t == "chain" || t == "ladder" || t == "fan" || t == "skip" ||
           t == "lattice" || t == "random";
}

namespace detail {
// One graph as a local edge list (u < v), numbered 0..nn-1, 0 = src, nn-1 = sink.
struct LocalGraph { int nn = 0; std::vector<std::pair<int,int>> edges; };

inline LocalGraph gen_one(const std::string& type, int n, std::mt19937& rng) {
    LocalGraph g;
    n = std::max(n, 1);
    if (type == "chain") {
        g.nn = n + 2;
        for (int i = 0; i + 1 < g.nn; ++i) g.edges.push_back({i, i + 1});
    } else if (type == "ladder") {
        const int w = 4, layers = std::max(1, n / w);
        g.nn = layers * w + 2;
        const int sink = g.nn - 1;
        for (int j = 0; j < w; ++j) g.edges.push_back({0, 1 + j});
        for (int l = 0; l + 1 < layers; ++l)
            for (int a = 0; a < w; ++a)
                for (int b = 0; b < w; ++b)
                    g.edges.push_back({1 + l * w + a, 1 + (l + 1) * w + b});
        for (int j = 0; j < w; ++j) g.edges.push_back({1 + (layers - 1) * w + j, sink});
    } else if (type == "fan") {
        g.nn = n + 2;
        for (int i = 1; i <= n; ++i) { g.edges.push_back({0, i}); g.edges.push_back({i, n + 1}); }
    } else if (type == "skip") {
        g.nn = n + 2;
        const int sink = g.nn - 1;
        for (int i = 0; i < sink; ++i)
            for (int d = 1; d <= 3; ++d) {
                if (d == 2 && i == 0) continue;      // keep src fan-out simple
                int j = i + (d == 1 ? 1 : d);
                if (j <= sink) g.edges.push_back({i, j});
            }
    } else if (type == "lattice") {
        // choose L so the expected word count is ~n: each position starts
        // 1 (len-1) + 5*0.35 = 2.75 words on average.
        const int L = std::max(2, (int)(n / 2.75 + 0.5));
        std::bernoulli_distribution keep(0.35);
        std::vector<std::pair<int,int>> spans;   // (start, end)
        for (int a = 0; a < L; ++a)
            for (int len = 1; len <= 6 && a + len <= L; ++len)
                if (len == 1 || keep(rng)) spans.push_back({a, a + len});
        std::sort(spans.begin(), spans.end());   // by start, then end: topological
        g.nn = (int)spans.size() + 2;
        const int sink = g.nn - 1;
        std::vector<std::vector<int>> starts_at(L + 1);
        for (int i = 0; i < (int)spans.size(); ++i) starts_at[spans[i].first].push_back(1 + i);
        for (int v : starts_at[0]) g.edges.push_back({0, v});
        for (int i = 0; i < (int)spans.size(); ++i) {
            const int e = spans[i].second;
            if (e == L) g.edges.push_back({1 + i, sink});
            else for (int v : starts_at[e]) g.edges.push_back({1 + i, v});
        }
    } else {  // random
        g.nn = n + 2;
        const int sink = g.nn - 1;
        std::uniform_int_distribution<int> nparents(1, 4);
        std::vector<int> has_out(g.nn, 0);
        g.edges.push_back({0, 1}); has_out[0] = 1;
        for (int i = 2; i <= n; ++i) {
            const int lo = std::max(0, i - 8);
            std::vector<int> cand;
            for (int p = lo; p < i - 1; ++p) cand.push_back(p);
            std::shuffle(cand.begin(), cand.end(), rng);
            const int k = std::min((int)cand.size(), nparents(rng) - 1);
            g.edges.push_back({i - 1, i}); has_out[i - 1] = 1;
            for (int j = 0; j < k; ++j) { g.edges.push_back({cand[j], i}); has_out[cand[j]] = 1; }
        }
        for (int i = 1; i <= n; ++i) if (!has_out[i] || i == n) g.edges.push_back({i, sink});
    }
    std::sort(g.edges.begin(), g.edges.end());
    g.edges.erase(std::unique(g.edges.begin(), g.edges.end()), g.edges.end());
    return g;
}
}  // namespace detail

// Build G graphs of family `type` with ~n interior nodes each, random node
// features in [-1, 1] of width feat_dim (so the biaffine has something to
// score), deterministic in `seed`.
inline cushr::Lattice make_synthetic(const std::string& type, int G, int n,
                                     int feat_dim, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<int> row_ptr{0}, col_idx, topo, sent_off{0};
    std::vector<float> feats;
    std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
    int base = 0;
    for (int gi = 0; gi < G; ++gi) {
        detail::LocalGraph g = detail::gen_one(type, n, rng);
        std::vector<std::vector<int>> out(g.nn);
        for (auto& e : g.edges) out[e.first].push_back(e.second);
        std::vector<int> lvl(g.nn, 0);
        for (int u = 0; u < g.nn; ++u)               // indices are topological
            for (int v : out[u]) lvl[v] = std::max(lvl[v], lvl[u] + 1);
        for (int u = 0; u < g.nn; ++u) {
            for (int v : out[u]) col_idx.push_back(base + v);
            row_ptr.push_back((int)col_idx.size());
            topo.push_back(lvl[u]);
            for (int f = 0; f < feat_dim; ++f) feats.push_back(uf(rng));
        }
        base += g.nn;
        sent_off.push_back(base);
    }
    return cushr::Lattice(std::move(row_ptr), std::move(col_idx), std::move(topo),
                          std::move(sent_off), std::move(feats), feat_dim);
}

}  // namespace cushr_bench
