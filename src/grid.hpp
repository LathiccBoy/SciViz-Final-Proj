#pragma once
// Scalar field on a regular grid + a synthetic test field + an ESRI ASCII grid loader
// (OpenTopography can export "AAIGrid"/.asc, or convert GeoTIFF with:
//   gdal_translate -of AAIGrid in.tif out.asc)
#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Grid {
    int nx = 0, ny = 0;       // number of samples (cells are (nx-1) x (ny-1))
    std::vector<float> v;     // row-major: v[j*nx + i], j = 0 is the bottom row
    float minv = 0.f, maxv = 1.f;

    float at(int i, int j) const { return v[size_t(j) * nx + i]; }

    void updateRange() {
        auto mm = std::minmax_element(v.begin(), v.end());
        minv = *mm.first;
        maxv = *mm.second;
    }
};

// Sum of Gaussian bumps plus a ripple term. Smooth, with saddles and closed loops,
// so every marching squares case (including the ambiguous ones) gets exercised.
inline Grid makeTestField(int nx, int ny) {
    Grid g;
    g.nx = nx;
    g.ny = ny;
    g.v.resize(size_t(nx) * ny);
    struct Bump { float cx, cy, s, a; };
    const Bump bumps[] = {
        {-0.5f, -0.3f, 0.25f, 1.0f}, {0.4f, 0.5f, 0.30f, 0.8f},
        {0.6f, -0.5f, 0.15f, -0.6f}, {-0.3f, 0.6f, 0.20f, 0.5f},
    };
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            float x = 2.f * i / (nx - 1) - 1.f;
            float y = 2.f * j / (ny - 1) - 1.f;
            float f = 0.05f * std::sin(14.f * x) * std::cos(11.f * y);
            for (const Bump& b : bumps) {
                float dx = x - b.cx, dy = y - b.cy;
                f += b.a * std::exp(-(dx * dx + dy * dy) / (2.f * b.s * b.s));
            }
            g.v[size_t(j) * nx + i] = f;
        }
    }
    g.updateRange();
    return g;
}

// Minimal ESRI ASCII grid reader. NODATA cells are replaced by the minimum valid value
// (crude, but keeps the field finite; handle properly once you care about coastlines/voids).
inline Grid loadAsc(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);

    int ncols = 0, nrows = 0;
    double nodata = -9999.0;
    in >> std::ws;
    while (std::isalpha(in.peek())) {
        std::string key;
        double val;
        in >> key >> val >> std::ws;
        std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) { return std::tolower(c); });
        if (key == "ncols") ncols = int(val);
        else if (key == "nrows") nrows = int(val);
        else if (key == "nodata_value") nodata = val;
    }
    if (ncols < 2 || nrows < 2) throw std::runtime_error("bad .asc header");

    Grid g;
    g.nx = ncols;
    g.ny = nrows;
    g.v.resize(size_t(ncols) * nrows);
    float minValid = 1e30f;
    std::vector<char> invalid(g.v.size(), 0);
    for (int row = 0; row < nrows; ++row) {          // file rows run top -> bottom
        int j = nrows - 1 - row;                     // flip so +y is up
        for (int i = 0; i < ncols; ++i) {
            double d;
            if (!(in >> d)) throw std::runtime_error("truncated .asc data");
            size_t k = size_t(j) * ncols + i;
            if (d == nodata) { invalid[k] = 1; continue; }
            g.v[k] = float(d);
            minValid = std::min(minValid, g.v[k]);
        }
    }
    for (size_t k = 0; k < g.v.size(); ++k)
        if (invalid[k]) g.v[k] = minValid;
    g.updateRange();
    return g;
}
