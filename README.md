# CS453 Scientific Visualization Final Project

This project aims to test the efficiency of different Marching Squares implementation and optimizations. Currently we have
- (1) Basic
- (2) Multithreaded
- (3) Min/Max Pyramid
- (4) Row-Cached Edges

Build
- ``cmake -B build && cmake --build build -j``
- (Needs GLFW, libepoxy, and OpenMP)

Usage
- ./contour                 (synthetic field, 1024x1024, 12 levels)
- ./contour --size 4096     (bigger synthetic field)
- ./contour --asc dem.asc   (OpenTopography ESRI ASCII grid)
- ./contour --bench         (benchmark only (no window))

Controls
- Number Keys 1-9: select algorithm
- Arrow Keys Up/Down: change level count
- F: toggle colors
- B: benchmark
- Esc: quit
