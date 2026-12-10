#include "algorithms.hpp"
#include <cstdint>
#include "omp.h"

// Cell layout (corner order, counter-clockwise from bottom-left):
//
//   3 ---e2--- 2
//   |          |
//   e3         e1
//   |          |
//   0 ---e0--- 1
//
// Case index: bit k set if corner k is >= iso.
// kSegs[case] = up to two segments, each a pair of edge ids; -1 terminates.
static const int8_t kSegs[16][4] = {
    {-1, -1, -1, -1},  // 0
    { 3,  0, -1, -1},  // 1
    { 0,  1, -1, -1},  // 2
    { 3,  1, -1, -1},  // 3
    { 1,  2, -1, -1},  // 4
    { 3,  0,  1,  2},  // 5  saddle (corners 0,2 inside): default = separate
    { 0,  2, -1, -1},  // 6
    { 3,  2, -1, -1},  // 7
    { 3,  2, -1, -1},  // 8
    { 0,  2, -1, -1},  // 9
    { 0,  1,  3,  2},  // 10 saddle (corners 1,3 inside): default = separate
    { 1,  2, -1, -1},  // 11
    { 3,  1, -1, -1},  // 12
    { 0,  1, -1, -1},  // 13
    { 3,  0, -1, -1},  // 14
    {-1, -1, -1, -1},  // 15
};

//edge -> (corner a, corner b) and corner offsets within cell
static const int kEdgeA[4] = {0, 1, 3, 0};
static const int kEdgeB[4] = {1, 2, 2, 3};
static const int kOx[4] = {0, 1, 1, 0};
static const int kOy[4] = {0, 0, 1, 1};

static inline void edgePoint(int e, int i, int j, const float c[4], float iso, float& x, float& y) {
    int a = kEdgeA[e], b = kEdgeB[e];
    float t = (iso - c[a]) / (c[b] - c[a]);  //c[a], c[b] straddle iso, so never 0/0
    x = float(i + kOx[a]) + t * float(kOx[b] - kOx[a]);
    y = float(j + kOy[a]) + t * float(kOy[b] - kOy[a]);
}

// Baseline: visit every cell, 16-case table, linear interpolation, no vertex sharing
static void msBaseline(const Grid& g, float iso, SegmentList& out) {
    if (g.nx < 2 || g.ny < 2 || iso < g.minv || iso > g.maxv) {
        return;
    }
    for (int j = 0; j < g.ny - 1; ++j) {
        for (int i = 0; i < g.nx - 1; ++i) {
            const float c[4] = {g.at(i, j), g.at(i + 1, j), g.at(i + 1, j + 1), g.at(i, j + 1)};
            int idx = (c[0] >= iso) | ((c[1] >= iso) << 1) | ((c[2] >= iso) << 2) | ((c[3] >= iso) << 3);
            if (idx == 0 || idx == 15) continue;

            //resolve saddles with cell-center average
            if (idx == 5 || idx == 10) {
                float center = 0.25f * (c[0] + c[1] + c[2] + c[3]);
                if (center >= iso) idx = (idx == 5) ? 10 : 5;  //connected interpretation
            }

            const int8_t* s = kSegs[idx];
            for (int k = 0; k < 4 && s[k] >= 0; k += 2) {
                Segment seg;
                edgePoint(s[k], i, j, c, iso, seg.x0, seg.y0);
                edgePoint(s[k + 1], i, j, c, iso, seg.x1, seg.y1);
                out.push_back(seg);
            }
        }
    }
}

// Multi-threaded: runs the base algoithm in parallel across max threads, using static load balancing and per thread local buffers
static void msThreads(const Grid& g, float iso, SegmentList& out) {
    if (g.nx < 2 || g.ny < 2 || iso < g.minv || iso > g.maxv) return;
    const int cellsX = g.nx - 1, cellsY = g.ny - 1;

    const size_t nThreads = static_cast<size_t>(omp_get_max_threads());
    std::vector<SegmentList> parts(nThreads);

    #pragma omp parallel
    {
        SegmentList& local = parts[size_t(omp_get_thread_num())];

        #pragma omp for schedule(static)
        for (int j = 0; j < cellsY; ++j) {
            for (int i = 0; i < cellsX; ++i) {
                const float c[4] = {g.at(i, j), g.at(i + 1, j), g.at(i + 1, j + 1), g.at(i, j + 1)};
                int idx = (c[0] >= iso) | ((c[1] >= iso) << 1) | ((c[2] >= iso) << 2) | ((c[3] >= iso) << 3);
                if (idx == 0 || idx == 15) continue;

                if (idx == 5 || idx == 10) {
                    float center = 0.25f * (c[0] + c[1] + c[2] + c[3]);
                    if (center >= iso) idx = (idx == 5) ? 10 : 5;
                }

                const int8_t* s = kSegs[idx];
                for (int k = 0; k < 4 && s[k] >= 0; k += 2) {
                    Segment seg;
                    edgePoint(s[k], i, j, c, iso, seg.x0, seg.y0);
                    edgePoint(s[k + 1], i, j, c, iso, seg.x1, seg.y1);
                    local.push_back(seg);
                }
            }
        }
    }
    size_t total = out.size();
    for (auto& p : parts) total += p.size();
    out.reserve(total);
    for (auto& p : parts) out.insert(out.end(), p.begin(), p.end());
}

// Shared per-cell emitter (identical logic to the baseline loop body for easy reuse in pyramid implementation)
static inline void emitCell(const Grid& g, int i, int j, float iso, SegmentList& out) {
    const float c[4] = {g.at(i, j), g.at(i + 1, j), g.at(i + 1, j + 1), g.at(i, j + 1)};
    int idx = (c[0] >= iso) | ((c[1] >= iso) << 1) | ((c[2] >= iso) << 2) | ((c[3] >= iso) << 3);
    if (idx == 0 || idx == 15) return;

    if (idx == 5 || idx == 10) {
        float center = 0.25f * (c[0] + c[1] + c[2] + c[3]);
        if (center >= iso) idx = (idx == 5) ? 10 : 5;
    }

    const int8_t* s = kSegs[idx];
    for (int k = 0; k < 4 && s[k] >= 0; k += 2) {
        Segment seg;
        edgePoint(s[k], i, j, c, iso, seg.x0, seg.y0);
        edgePoint(s[k + 1], i, j, c, iso, seg.x1, seg.y1);
        out.push_back(seg);
    }
}

// Min/max pyramid
//
// Level 0 holds one node per TILE x TILE block of cells; each higher level merges 2x2 nodes
// of the level below until a single root remains. A node stores the min/max of every grid.
// The pyramid depends only on the grid, so it is built once and cached. The first call on a
// new grid pays the O(N) build cost; later calls (other isovalues) do not.

static constexpr int kTile = 8;  //cells per tile side at level 0 - tunable between 4 and 32

namespace {
struct MinMax { float lo, hi; };
struct PyramidLevel {
    int w = 0, h = 0;
    std::vector<MinMax> n;
    const MinMax& at(int x, int y) const { return n[size_t(y) * w + x]; }
};
struct Pyramid {
    const float* key = nullptr;  //identity of the grid this was built for
    int nx = 0, ny = 0;
    float minv = 0.f, maxv = 0.f;
    std::vector<PyramidLevel> levels;  //levels[0] = finest
};

Pyramid gPyramid;

void buildPyramid(const Grid& g, Pyramid& p) {
    p.key = g.v.data();
    p.nx = g.nx;
    p.ny = g.ny;
    p.minv = g.minv;
    p.maxv = g.maxv;
    p.levels.clear();

    const int cellsX = g.nx - 1, cellsY = g.ny - 1;

    //level 0: scan samples covered by each tile
    PyramidLevel l0;
    l0.w = (cellsX + kTile - 1) / kTile;
    l0.h = (cellsY + kTile - 1) / kTile;
    l0.n.resize(size_t(l0.w) * l0.h);
    for (int ty = 0; ty < l0.h; ++ty) {
        for (int tx = 0; tx < l0.w; ++tx) {
            int x0 = tx * kTile, x1 = std::min(x0 + kTile, cellsX);  //sample range [x0, x1]
            int y0 = ty * kTile, y1 = std::min(y0 + kTile, cellsY);
            float lo = g.at(x0, y0), hi = lo;
            for (int y = y0; y <= y1; ++y) {
                const float* row = &g.v[size_t(y) * g.nx];
                for (int x = x0; x <= x1; ++x) {
                    lo = std::min(lo, row[x]);
                    hi = std::max(hi, row[x]);
                }
            }
            l0.n[size_t(ty) * l0.w + tx] = {lo, hi};
        }
    }
    p.levels.push_back(std::move(l0));

    //higher levels: merge 2x2 children until one node left
    while (p.levels.back().w > 1 || p.levels.back().h > 1) {
        const PyramidLevel& c = p.levels.back();
        PyramidLevel u;
        u.w = (c.w + 1) / 2;
        u.h = (c.h + 1) / 2;
        u.n.resize(size_t(u.w) * u.h);
        for (int y = 0; y < u.h; ++y) {
            for (int x = 0; x < u.w; ++x) {
                MinMax m = c.at(2 * x, 2 * y);
                for (int dy = 0; dy < 2; ++dy) {
                    for (int dx = 0; dx < 2; ++dx) {
                        int cx = 2 * x + dx, cy = 2 * y + dy;
                        if (cx < c.w && cy < c.h) {
                            const MinMax& k = c.at(cx, cy);
                            m.lo = std::min(m.lo, k.lo);
                            m.hi = std::max(m.hi, k.hi);
                        }
                    }
                }
                u.n[size_t(y) * u.w + x] = m;
            }
        }
        p.levels.push_back(std::move(u));
    }
}

void descend(const Grid& g, const Pyramid& p, int level, int x, int y, float iso, SegmentList& out) {
    const MinMax& m = p.levels[size_t(level)].at(x, y);
    if (m.hi < iso || m.lo >= iso) return;  //block cannot contain the contour

    if (level == 0) {
        const int i0 = x * kTile, i1 = std::min(i0 + kTile, g.nx - 1);
        const int j0 = y * kTile, j1 = std::min(j0 + kTile, g.ny - 1);
        for (int j = j0; j < j1; ++j)
            for (int i = i0; i < i1; ++i) emitCell(g, i, j, iso, out);
        return;
    }

    const PyramidLevel& child = p.levels[size_t(level - 1)];
    for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
            int cx = 2 * x + dx, cy = 2 * y + dy;
            if (cx < child.w && cy < child.h) descend(g, p, level - 1, cx, cy, iso, out);
        }
    }
}
}

static void msPyramid(const Grid& g, float iso, SegmentList& out) {
    if (g.nx < 2 || g.ny < 2) return;
    //rebuild if this is a different grid (pointer, size or range changed)
    if (gPyramid.key != g.v.data() || gPyramid.nx != g.nx || gPyramid.ny != g.ny ||
        gPyramid.minv != g.minv || gPyramid.maxv != g.maxv)
        buildPyramid(g, gPyramid);
    descend(g, gPyramid, int(gPyramid.levels.size()) - 1, 0, 0, iso, out);
}

// Row-cached edges
//
// In baseline every grid edge is shared by two cells, so each crossing is interpolated twice and each sample is compared against iso four times.
// This sweeps row by row and compute each of these things once:
//   - inside-bit per sample, for the bottom and top sample row of the current cell row
//   - x position of crossings on horizontal edges of those two rows (hxB/hxT)
//   - y position of crossings on the vertical edges between them (vy)
// Cells then only combine cached bits into a case index and look up cached positions.
// Every crossing is interpolated from the lower-index sample to the higher-index one.

static void msRowCache(const Grid& g, float iso, SegmentList& out) {
    if (g.nx < 2 || g.ny < 2) return;
    const int nx = g.nx, cellsX = nx - 1, cellsY = g.ny - 1;

    const size_t nSamples = static_cast<size_t>(nx), nCells = static_cast<size_t>(cellsX);
    std::vector<uint8_t> inB(nSamples), inT(nSamples);
    std::vector<float> hxB(nCells), hxT(nCells), vy(nSamples);

    //classify sample row and interpolate crossings on horizontal edges
    auto prepareRow = [&](int j, uint8_t* in, float* hx) {
        const float* r = &g.v[size_t(j) * nx];
        for (int i = 0; i < nx; ++i) in[i] = r[i] >= iso;
        for (int i = 0; i < cellsX; ++i) hx[i] = float(i) + (iso - r[i]) / (r[i + 1] - r[i]);
    };

    prepareRow(0, inB.data(), hxB.data());

    for (int j = 0; j < cellsY; ++j) {
        prepareRow(j + 1, inT.data(), hxT.data());

        //vertical edges between sample rows j and j+1
        const float* rb = &g.v[size_t(j) * nx];
        const float* rt = &g.v[size_t(j + 1) * nx];
        for (int i = 0; i < nx; ++i) vy[i] = float(j) + (iso - rb[i]) / (rt[i] - rb[i]);

        for (int i = 0; i < cellsX; ++i) {
            int idx = inB[i] | (inB[i + 1] << 1) | (inT[i + 1] << 2) | (inT[i] << 3);
            if (idx == 0 || idx == 15) continue;

            if (idx == 5 || idx == 10) {
                float center = 0.25f * (rb[i] + rb[i + 1] + rt[i + 1] + rt[i]);
                if (center >= iso) idx = (idx == 5) ? 10 : 5;
            }

            auto point = [&](int e, float& x, float& y) {
                switch (e) {
                    case 0: x = hxB[i]; y = float(j); break;        //bottom
                    case 1: x = float(i + 1); y = vy[i + 1]; break; //right
                    case 2: x = hxT[i]; y = float(j + 1); break;    //top
                    default: x = float(i); y = vy[i]; break;        //left
                }
            };

            const int8_t* s = kSegs[idx];
            for (int k = 0; k < 4 && s[k] >= 0; k += 2) {
                Segment seg;
                point(s[k], seg.x0, seg.y0);
                point(s[k + 1], seg.x1, seg.y1);
                out.push_back(seg);
            }
        }

        std::swap(inB, inT);
        std::swap(hxB, hxT);
    }
}

const std::vector<Algorithm>& algorithms() {
    static const std::vector<Algorithm> list = {
        {"baseline", msBaseline},
        {"multithreaded", msThreads},
        {"cell-skip (min/max pyramid)", msPyramid},
        {"row-cached edges", msRowCache},
    };
    return list;
}
