#pragma once
#include <vector>
#include "grid.hpp"

// Output primitive: one line segment in grid-index coordinates, two consecutive vertices per segment
struct Segment { float x0, y0, x1, y1; };
using SegmentList = std::vector<Segment>;

// Extractor appends the iso-contour at iso to out
using ExtractFn = void (*)(const Grid& grid, float iso, SegmentList& out);

struct Algorithm {
    const char* name;
    ExtractFn fn;
};

// New variants in marching_squares.cpp show up in both the viewer and the benchmark automatically
const std::vector<Algorithm>& algorithms();
