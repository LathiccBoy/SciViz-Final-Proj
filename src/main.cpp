// Marching squares playground: interactive viewer + headless benchmark.
//
//   ./contour                    synthetic field, 1024x1024, 12 levels
//   ./contour --size 4096        bigger synthetic field
//   ./contour --asc dem.asc      OpenTopography ESRI ASCII grid
//   ./contour --bench            benchmark only (no window)
//
// Viewer keys: 1-9 select algorithm | Up/Down change level count | F toggle field | B benchmark | Esc quit

#include <epoxy/gl.h>   //switched from glew for arch linux wayland compat
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "algorithms.hpp"
#include "grid.hpp"

// ---------------------------------------------------------------- helpers

static std::vector<float> makeLevels(const Grid& g, int n) {
    std::vector<float> v;
    for (int k = 1; k <= n; ++k) v.push_back(g.minv + (g.maxv - g.minv) * float(k) / float(n + 1));
    return v;
}

static void extractAll(const Algorithm& alg, const Grid& g, const std::vector<float>& levels, SegmentList& out) {
    out.clear();
    for (float iso : levels) alg.fn(g, iso, out);
}

static void runBenchmark(const Grid& g, int nLevels) {
    using clock = std::chrono::steady_clock;
    const int warmup = 3, runs = 20;
    auto levels = makeLevels(g, nLevels);
    double cells = double(nLevels) * (g.nx - 1) * (g.ny - 1);

    std::printf("\nGrid %d x %d, %d levels, %d runs (median)\n", g.nx, g.ny, nLevels, runs);
    std::printf("%-32s %10s %10s %12s %12s\n", "algorithm", "median ms", "min ms", "Mcells/s", "segments");

    size_t refCount = 0;
    SegmentList out;
    for (size_t a = 0; a < algorithms().size(); ++a) {
        const Algorithm& alg = algorithms()[a];
        for (int w = 0; w < warmup; ++w) extractAll(alg, g, levels, out);
        std::vector<double> t;
        for (int r = 0; r < runs; ++r) {
            auto t0 = clock::now();
            extractAll(alg, g, levels, out);
            auto t1 = clock::now();
            t.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        std::sort(t.begin(), t.end());
        double med = t[t.size() / 2];
        if (a == 0) refCount = out.size();
        std::printf("%-32s %10.3f %10.3f %12.1f %12zu%s\n", alg.name, med, t.front(), cells / (med * 1e3),
                    out.size(), out.size() == refCount ? "" : "   <-- differs from reference!");
    }
    std::printf("\n");
}

// ---------------------------------------------------------------- GL

static GLuint compile(GLenum type, const char* src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[2048];
        glGetShaderInfoLog(s, sizeof log, nullptr, log);
        std::fprintf(stderr, "shader error:\n%s\n", log);
        std::exit(1);
    }
    return s;
}

static GLuint makeProgram(const char* vs, const char* fs) {
    GLuint p = glCreateProgram();
    GLuint a = compile(GL_VERTEX_SHADER, vs), b = compile(GL_FRAGMENT_SHADER, fs);
    glAttachShader(p, a);
    glAttachShader(p, b);
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) { std::fprintf(stderr, "link error\n"); std::exit(1); }
    glDeleteShader(a);
    glDeleteShader(b);
    return p;
}

// Contour lines: vertices are in grid-index coordinates.
static const char* kLineVS = R"(#version 330 core
layout(location = 0) in vec2 aPos;
uniform vec2 uGridMax;   // (nx-1, ny-1)
uniform vec2 uScale;     // aspect-fit scale
void main() {
    vec2 ndc = (aPos / uGridMax * 2.0 - 1.0) * uScale;
    gl_Position = vec4(ndc, 0.0, 1.0);
}
)";
static const char* kLineFS = R"(#version 330 core
out vec4 frag;
void main() { frag = vec4(1.0, 1.0, 1.0, 1.0); }
)";

// Field background: attribute-less quad, colormapped in the fragment shader.
static const char* kFieldVS = R"(#version 330 core
out vec2 vUV;
uniform vec2 uScale;
void main() {
    vec2 uv = vec2(gl_VertexID & 1, gl_VertexID >> 1);
    vUV = uv;
    gl_Position = vec4((uv * 2.0 - 1.0) * uScale, 0.0, 1.0);
}
)";
static const char* kFieldFS = R"(#version 330 core
in vec2 vUV;
out vec4 frag;
uniform sampler2D uField;
uniform vec2 uGridSize;  // (nx, ny)
uniform vec2 uRange;     // (min, max)
void main() {
    // sample i of the grid sits at texel center (i+0.5)/n; map uv=0..1 onto sample 0..n-1
    vec2 uv = (vUV * (uGridSize - 1.0) + 0.5) / uGridSize;
    float t = clamp((texture(uField, uv).r - uRange.x) / (uRange.y - uRange.x), 0.0, 1.0);
    vec3 lo = vec3(0.05, 0.10, 0.35), mid = vec3(0.15, 0.45, 0.30), hi = vec3(0.85, 0.75, 0.55);
    vec3 c = t < 0.5 ? mix(lo, mid, t * 2.0) : mix(mid, hi, t * 2.0 - 1.0);
    frag = vec4(c * 0.6, 1.0);
}
)";

struct App {
    Grid grid;
    int levels = 12;
    int algIndex = 0;
    bool showField = true;
    bool dirty = true;
    bool bench = false;
};

static void onKey(GLFWwindow* w, int key, int, int action, int) {
    if (action != GLFW_PRESS) return;
    App* app = static_cast<App*>(glfwGetWindowUserPointer(w));
    if (key == GLFW_KEY_ESCAPE) glfwSetWindowShouldClose(w, GLFW_TRUE);
    else if (key >= GLFW_KEY_1 && key <= GLFW_KEY_9) {
        size_t i = size_t(key - GLFW_KEY_1);
        if (i < algorithms().size()) { app->algIndex = int(i); app->dirty = true; }
    }
    else if (key == GLFW_KEY_UP) {
        app->levels = std::min(app->levels + 1, 200);
        app->dirty = true;
    }
    else if (key == GLFW_KEY_DOWN) {
        app->levels = std::max(app->levels - 1, 1);
        app->dirty = true;
    }
    else if (key == GLFW_KEY_F) app->showField = !app->showField;
    else if (key == GLFW_KEY_B) app->bench = true;
}

int main(int argc, char** argv) {
    int size = 1024, levels = 12;
    std::string ascPath;
    bool benchOnly = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--size") && i + 1 < argc) size = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--asc") && i + 1 < argc) ascPath = argv[++i];
        else if (!std::strcmp(argv[i], "--levels") && i + 1 < argc) levels = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--bench")) benchOnly = true;
        else { std::fprintf(stderr, "unknown arg %s\n", argv[i]); return 1; }
    }

    App app;
    app.levels = levels;
    try {
        app.grid = ascPath.empty() ? makeTestField(size, size) : loadAsc(ascPath);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    const Grid& g = app.grid;
    std::printf("Loaded %d x %d grid, range [%g, %g]\n", g.nx, g.ny, g.minv, g.maxv);

    if (benchOnly) { runBenchmark(g, levels); return 0; }

    // ---- window + GL
    if (!glfwInit()) return 1;
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
#ifdef __APPLE__
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
#endif
    GLFWwindow* win = glfwCreateWindow(1000, 1000, "contours", nullptr, nullptr);
    if (!win) { std::fprintf(stderr, "window creation failed\n"); return 1; }
    glfwMakeContextCurrent(win);
    glfwSwapInterval(1);
    glfwSetWindowUserPointer(win, &app);
    glfwSetKeyCallback(win, onKey);

    GLuint lineProg = makeProgram(kLineVS, kLineFS);
    GLuint fieldProg = makeProgram(kFieldVS, kFieldFS);

    GLuint tex;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, g.nx, g.ny, 0, GL_RED, GL_FLOAT, g.v.data());
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    GLuint vaoEmpty, vaoLines, vbo;
    glGenVertexArrays(1, &vaoEmpty);
    glGenVertexArrays(1, &vaoLines);
    glGenBuffers(1, &vbo);
    glBindVertexArray(vaoLines);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), nullptr);

    SegmentList segs;
    GLsizei vertexCount = 0;

    while (!glfwWindowShouldClose(win)) {
        glfwPollEvents();

        if (app.bench) { runBenchmark(g, app.levels); app.bench = false; }

        if (app.dirty) {
            using clock = std::chrono::steady_clock;
            const Algorithm& alg = algorithms()[size_t(app.algIndex)];
            auto lv = makeLevels(g, app.levels);
            auto t0 = clock::now();
            extractAll(alg, g, lv, segs);
            double ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();

            glBindBuffer(GL_ARRAY_BUFFER, vbo);
            glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(segs.size() * sizeof(Segment)), segs.data(), GL_DYNAMIC_DRAW);
            vertexCount = GLsizei(segs.size() * 2);

            char title[256];
            std::snprintf(title, sizeof title, "[%s] %d levels, %zu segments, %.2f ms", alg.name, app.levels,
                          segs.size(), ms);
            glfwSetWindowTitle(win, title);
            app.dirty = false;
        }

        int fw, fh;
        glfwGetFramebufferSize(win, &fw, &fh);
        glViewport(0, 0, fw, fh);
        glClearColor(0.f, 0.f, 0.f, 1.f);
        glClear(GL_COLOR_BUFFER_BIT);

        float winAspect = fh > 0 ? float(fw) / float(fh) : 1.f;
        float gridAspect = float(g.nx) / float(g.ny);
        float sx = 1.f, sy = 1.f;
        if (winAspect > gridAspect) sx = gridAspect / winAspect; else sy = winAspect / gridAspect;

        if (app.showField) {
            glUseProgram(fieldProg);
            glUniform2f(glGetUniformLocation(fieldProg, "uScale"), sx, sy);
            glUniform2f(glGetUniformLocation(fieldProg, "uGridSize"), float(g.nx), float(g.ny));
            glUniform2f(glGetUniformLocation(fieldProg, "uRange"), g.minv, g.maxv);
            glBindTexture(GL_TEXTURE_2D, tex);
            glBindVertexArray(vaoEmpty);
            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        }

        glUseProgram(lineProg);
        glUniform2f(glGetUniformLocation(lineProg, "uGridMax"), float(g.nx - 1), float(g.ny - 1));
        glUniform2f(glGetUniformLocation(lineProg, "uScale"), sx, sy);
        glBindVertexArray(vaoLines);
        glDrawArrays(GL_LINES, 0, vertexCount);

        glfwSwapBuffers(win);
    }

    glfwTerminate();
    return 0;
}
