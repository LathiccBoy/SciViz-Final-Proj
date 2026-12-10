#pragma once
#include <vector>
#include "grid.hpp"

// Output primitive: one line segment in grid-index coordinates
// (x in [0, nx-1], y in [0, ny-1]). Two consecutive vertices per segment, so a
// std::vector<Segment> can be uploaded directly as a GL_LINES vertex buffer.
struct Segment { float x0, y0, x1, y1; };
using SegmentList = std::vector<Segment>;

// An extractor APPENDS the iso-contour at `iso` to `out` (caller clears).
using ExtractFn = void (*)(const Grid& grid, float iso, SegmentList& out);

struct Algorithm {
    const char* name;
    ExtractFn fn;
};

// Registry. Add new variants in marching_squares.cpp and they show up in both the
// viewer (keys 1-9) and the benchmark automatically. Index 0 is the reference.
const std::vector<Algorithm>& algorithms();
