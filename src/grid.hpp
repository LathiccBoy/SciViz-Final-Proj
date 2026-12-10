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
    int nx = 0, ny = 0;       // number of samples
    std::vector<float> v;     // row-major: v[j*nx + i]
    float minv = 0.f, maxv = 1.f;

    float at(int i, int j) const { return v[size_t(j) * nx + i]; }

    void updateRange() {
        auto mm = std::minmax_element(v.begin(), v.end());
        minv = *mm.first;
        maxv = *mm.second;
    }
};

// Sum of Gaussian bumps plus a ripple term. Smooth with saddles and closed loops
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
