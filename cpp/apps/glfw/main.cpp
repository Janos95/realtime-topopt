// Windowed frontend (GLFW): the same interactive demo as the web page, natively.
//   drag: orbit   wheel: zoom   arrows: one axis   squares: two axes   load center: view plane
//   1 2 3 4: scene (4: footbridge, with spline and clearance-box handles)   G: next grid size   Space: pause   R: restart   L: studio / classic look   Esc: quit
//
//   topopt_window [--scene base|corners|deck|footbridge] [--n N] [--size WxH] [--fullscreen] [--k K] [--budget MS] [--maxpix P]
//                 [--report SECONDS]     run for SECONDS after the solver is ready, print the frame pacing, exit
//                 [--replay | --selftest]  scripted mouse session with pacing report, or a shorter smoke test
//                 [--platform x11|wayland]   window system (default: GLFW's choice)
//                 [--present fifo|mailbox|immediate]   fifo (default) waits for the display's refresh
//                 [--sparse 0|1] [--coarse-start N]    sparse updates (default 1); the first N updates at half the resolution (default 120)
//                 [--coarse-move N]      up to N half-resolution updates after a move of the controls (default 32)
//
// Every frame shows the optimizer's current iterate. The adaptive scheduler runs at least one update
// per frame and uses GPU timestamps to estimate how many more fit in the budget.
#include "common/native.h"
#include "common/overlay.h"
#include "common/schedule.h"
#include "common/scenes.h"
#include "topopt/topopt.h"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

// GLFW's native access, declared here so that the X11 / Win32 headers are not needed
extern "C" {
#if defined(_WIN32)
void* glfwGetWin32Window(GLFWwindow* window);
#else
// (weak: a GLFW built for only one of the two window systems lacks the other pair)
void* glfwGetX11Display(void) __attribute__((weak));
unsigned long glfwGetX11Window(GLFWwindow* window) __attribute__((weak));
void* glfwGetWaylandDisplay(void) __attribute__((weak));
void* glfwGetWaylandWindow(GLFWwindow* window) __attribute__((weak));
#endif
}

namespace {

using V3 = std::array<double, 3>;

struct Args {
  std::string scene = "base", platform;
  wgpu::PresentMode present = wgpu::PresentMode::Fifo;
  uint32_t n = 256, width = 1280, height = 720;
  bool fullscreen = false;
  double k = -1, budget = app::kFrameBudgetMs, maxpix = 1.0e6, report = 0;
  int replayStride = 0;  // 1: full session, 4: quick self-test
};

Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; i++) {
    const std::string k = argv[i];
    auto next = [&]() -> const char* { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", k.c_str()); std::exit(2); } return argv[++i]; };
    if (k == "--scene") a.scene = next();
    else if (k == "--n") a.n = uint32_t(std::atoi(next()));
    else if (k == "--size") std::sscanf(next(), "%ux%u", &a.width, &a.height);
    else if (k == "--fullscreen") a.fullscreen = true;
    else if (k == "--k") a.k = std::atof(next());
    else if (k == "--budget") a.budget = std::atof(next());
    else if (k == "--maxpix") a.maxpix = std::atof(next());
    else if (k == "--report") a.report = std::atof(next());
    else if (k == "--sparse") app::demoOptions().sparse = std::atoi(next()) != 0;
    else if (k == "--coarse-start") app::demoOptions().coarseStart = std::atoi(next());
    else if (k == "--coarse-move") app::demoOptions().coarseOnMove = std::atoi(next());
    else if (k == "--replay") a.replayStride = 1;
    else if (k == "--selftest") a.replayStride = 4;
    else if (k == "--platform") a.platform = next();
    else if (k == "--present") {
      const std::string mode = next();
      if (mode == "mailbox") a.present = wgpu::PresentMode::Mailbox;
      else if (mode == "immediate") a.present = wgpu::PresentMode::Immediate;
      else if (mode == "fifo") a.present = wgpu::PresentMode::Fifo;
      else { std::fprintf(stderr, "unknown present mode %s\n", mode.c_str()); std::exit(2); }
    } else { std::fprintf(stderr, "usage: topopt_window [--scene base|corners|deck|footbridge] [--n N] [--size WxH] [--fullscreen] [--k K] [--budget MS] [--maxpix P] [--report SECONDS] [--replay | --selftest] [--platform x11|wayland] [--present fifo|mailbox|immediate]\n"); std::exit(2); }
  }
  return a;
}

// Screen deltas at 720p. Orbit uses the window width, as in onCursor. Times are in
// presented frames after setup, multiples of four so --selftest hits the same endpoints.
struct Gesture {
  int start, duration, handle;  // handle IDs as in hover, -1 for empty space
  double dx, dy;
  const char* name;
  int mode = 3;  // spline/box control, defaults to grabbing the handle itself
  V3 end{};  // observed position, in domain units
};
std::vector<Gesture> session(const std::string& scene) {
  constexpr int orbit = -1, x = 0, y = 1, z = 2, yz = 4, xz = 5, xy = 6, box = 100;
  if (scene == "base") return {
      {240, 52, y, 8, 120, "lower load"},
      {388, 36, x, -156, -42, "shorten span"},
      {480, 64, xy, 96, -154, "pull up and out"}};
  if (scene == "corners") return {
      {240, 48, z, -78, 45, "load near side"},
      {364, 40, y, 4, -108, "raise load"},
      {472, 60, z, 184, -90, "cross to far side"},
      {552, 20, yz, -24, 12, "trim depth"}};
  if (scene == "deck") return {
      {240, 80, y, 5, 164, "lower deck"},
      {440, 36, y, -3, -92, "raise deck"},
      {496, 20, xy, 6, 18, "trim height"}};
  // Try a dip in perspective, then look down to bend the deck in plan and move the box.
  return {
      {240, 56, 12, 10, 52, "lower middle", y},
      {396, 36, 12, -10, -50, "raise middle", y},
      {488, 68, orbit, 224, 472, "look down"},
      {592, 44, 11, 12, -72, "bend left", xz},
      {700, 48, 13, 6, 72, "bend right"},
      {840, 76, box, -24, -296, "clear passage", xz},
      {1004, 72, orbit, -396, -456, "inspect supports"}};
}

wgpu::Surface createSurface(const wgpu::Instance& instance, GLFWwindow* window) {
  wgpu::SurfaceDescriptor sd;
#if defined(_WIN32)
  wgpu::SurfaceSourceWindowsHWND src;
  src.hwnd = glfwGetWin32Window(window);
  src.hinstance = nullptr;
  sd.nextInChain = &src;
  return instance.CreateSurface(&sd);
#else
  if (glfwGetPlatform() == GLFW_PLATFORM_WAYLAND && glfwGetWaylandDisplay && glfwGetWaylandWindow) {
    wgpu::SurfaceSourceWaylandSurface src;
    src.display = glfwGetWaylandDisplay();
    src.surface = glfwGetWaylandWindow(window);
    sd.nextInChain = &src;
    return instance.CreateSurface(&sd);
  }
  if (!glfwGetX11Display || !glfwGetX11Window) return nullptr;
  wgpu::SurfaceSourceXlibWindow src;
  src.display = glfwGetX11Display();
  src.window = glfwGetX11Window(window);
  sd.nextInChain = &src;
  return instance.CreateSurface(&sd);
#endif
}

// ---------------------------------------------------------------- 2D pieces drawn by the app itself
// upscale: the renderer's image (at most ~1 megapixel) stretched over the window with linear filtering
const char* kUpscaleWGSL = R"(
@group(0) @binding(0) var S: texture_2d<f32>;
@group(0) @binding(1) var SM: sampler;
struct VO { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VO {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return VO(vec4f(p * 2.0 - 1.0, 0.0, 1.0), vec2f(p.x, 1.0 - p.y));
}
@fragment fn fs(v: VO) -> @location(0) vec4f { return vec4f(textureSampleLevel(S, SM, v.uv, 0.0).rgb, 1.0); }
)";
// overlay: colored triangles in window pixels (the load gizmo)
const char* kOverlayWGSL = R"(
struct U { size: vec2f, pad: vec2f };
@group(0) @binding(0) var<uniform> P: U;
struct VO { @builtin(position) pos: vec4f, @location(0) color: vec4f };
@vertex fn vs(@location(0) p: vec2f, @location(1) c: vec4f) -> VO {
  return VO(vec4f(p.x / P.size.x * 2.0 - 1.0, 1.0 - p.y / P.size.y * 2.0, 0.0, 1.0), c);
}
@fragment fn fs(v: VO) -> @location(0) vec4f { return v.color; }
)";

struct Color { float r, g, b, a; };
struct OverlayVertex { float x, y; Color c; };
struct Shapes {
  std::vector<OverlayVertex> v;
  void tri(double ax, double ay, double bx, double by, double cx, double cy, Color c) {
    v.push_back({float(ax), float(ay), c}); v.push_back({float(bx), float(by), c}); v.push_back({float(cx), float(cy), c});
  }
  struct Edge { double x0, y0, x1, y1; };
  static Edge edge(double x, double y, double dx, double dy, double w) {
    const double t = 0.5 * w / std::max(1e-6, std::hypot(dx, dy));
    return {x - t * dy, y + t * dx, x + t * dy, y - t * dx};
  }
  void strip(Edge a, Edge b, Color c) {
    tri(a.x0, a.y0, b.x0, b.y0, b.x1, b.y1, c);
    tri(a.x0, a.y0, b.x1, b.y1, a.x1, a.y1, c);
  }
  void line(double ax, double ay, double bx, double by, double w, Color c) {
    strip(edge(ax, ay, bx - ax, by - ay, w), edge(bx, by, bx - ax, by - ay, w), c);
  }
  void disc(double x, double y, double r, Color c) {
    const int n = 28;
    for (int i = 0; i < n; i++) {
      const double a0 = 6.283185307179586 * i / n, a1 = 6.283185307179586 * (i + 1) / n;
      tri(x, y, x + r * std::cos(a0), y + r * std::sin(a0), x + r * std::cos(a1), y + r * std::sin(a1), c);
    }
  }
};

struct App {
  Args args;
  GLFWwindow* window = nullptr;
  app::Gpu gpu;
  wgpu::Surface surface;
  wgpu::TextureFormat format = wgpu::TextureFormat::BGRA8Unorm;
  uint32_t fbW = 0, fbH = 0;  // framebuffer (surface) size
  uint32_t rW = 0, rH = 0;    // renderer size (capped at maxpix)

  const app::Scene* scene = nullptr;
  uint32_t n = 256;
  topopt::Grid grid;
  std::unique_ptr<topopt::Solver> solver;
  std::unique_ptr<topopt::Renderer> renderer;
  wgpu::Texture image;
  wgpu::TextureView imageView, canvas;
  wgpu::RenderPipeline upscale, overlay;
  wgpu::BindGroup upscaleBG, overlayBG;
  wgpu::Sampler linear;
  wgpu::Buffer overlayU, overlayVB;
  uint64_t overlayCap = 0;
  bool classic = false;

  topopt::Camera cam;
  topopt::Load load;
  bool pendingLoad = false, needVolume = true, running = true;
  int surfaceFailures = 0;

  // scheduler (as the web page)
  app::UpdateScheduler sched;
  uint64_t updates = 0, updCount = 0, frames = 0;
  double fpsT0 = 0, fps = 0, updRate = 0;
  // GPU time of frames
  wgpu::QuerySet qs;
  wgpu::Buffer qResolve;
  struct TsRead { wgpu::Buffer buf; std::shared_ptr<int> state = std::make_shared<int>(0); uint32_t k = 0; };  // state 0 free, 1 mapping, 2 mapped
  std::vector<TsRead> tsPool;
  // pacing report
  double readyAt = -1, lastFrameT = -1;
  std::vector<double> frameMs, gpuMs;
  uint64_t reportUpdates0 = 0;

  // Hover and drag share IDs: -1 background, 0..2 load axes, 3 center, 4..6 planes,
  // 10 + spline index, 100 box. Freeze the axis and grab offset on press.
  static constexpr int idle = -2;
  struct Drag {
    int handle = idle, axis = 0;
    V3 p0{};
    double m0x = 0, m0y = 0, lastX = 0, lastY = 0;
  } drag;
  int hover = -1, hoverMode = -1, selected = -1;
  int activeHandle() const { return drag.handle == idle ? hover : drag.handle; }
  bool pendingFB = false;
  std::optional<app::FootbridgeState> fb;
  std::vector<Gesture> gestures;
  std::optional<std::array<double, 2>> fakeCursor;

  double lx() const { return grid.lx(); }
  double lz() const { return grid.lz(); }

  void startScene(const app::Scene* sc) {
    scene = sc;
    pendingLoad = false; pendingFB = false; drag = {}; hover = hoverMode = selected = -1;
    app::startScene(*solver, *sc, load, fb);
    cam = sc->cam;
    updates = 0; needVolume = true; readyAt = -1;
  }

  void createSolver() {
    grid = {2 * n, n, n};
    renderer.reset();
    solver.reset();
    gpu.waitIdle();
    solver = std::make_unique<topopt::Solver>(gpu.device, grid, app::solverParams(*scene, grid.ny));
    createRenderer();
    sched = {args.budget, args.k};
    startScene(scene);
  }

  void createRenderer() {
    // the march costs per pixel, so the internal resolution is capped at ~1 megapixel and the image is upscaled
    const double s = std::min(1.0, std::sqrt(args.maxpix / (double(fbW) * fbH)));
    rW = std::max(64u, uint32_t(std::lround(fbW * s))); rH = std::max(36u, uint32_t(std::lround(fbH * s)));
    topopt::RendererOptions ro;
    ro.width = rW; ro.height = rH;
    ro.look = classic ? topopt::RendererOptions::Look::Classic : topopt::RendererOptions::Look::Studio;
    renderer = std::make_unique<topopt::Renderer>(gpu.device, grid, solver->phi(), ro);
    wgpu::TextureDescriptor td;
    td.size = {rW, rH, 1};
    td.format = wgpu::TextureFormat::RGBA8Unorm;
    td.usage = wgpu::TextureUsage::StorageBinding | wgpu::TextureUsage::TextureBinding;
    image = gpu.device.CreateTexture(&td);
    imageView = image.CreateView();
    wgpu::BindGroupEntry e[2];
    e[0].binding = 0; e[0].textureView = imageView;
    e[1].binding = 1; e[1].sampler = linear;
    wgpu::BindGroupDescriptor bd;
    bd.layout = upscale.GetBindGroupLayout(0);
    bd.entryCount = 2; bd.entries = e;
    upscaleBG = gpu.device.CreateBindGroup(&bd);
    needVolume = true;
  }

  bool updateSize() {
    int w, h;
    glfwGetFramebufferSize(window, &w, &h);
    const auto width = uint32_t(std::max(1, w)), height = uint32_t(std::max(1, h));
    if (fbW == width && fbH == height) return false;
    fbW = width; fbH = height;
    return true;
  }

  void configureSurface() {
    wgpu::SurfaceConfiguration cfg;
    cfg.device = gpu.device;
    cfg.format = format;
    cfg.width = fbW; cfg.height = fbH;
    cfg.presentMode = args.present;
    cfg.alphaMode = wgpu::CompositeAlphaMode::Opaque;
    surface.Configure(&cfg);
    // Smooth thin guides at subpixel positions without extra volume rays.
    wgpu::TextureDescriptor td;
    td.size = {fbW, fbH, 1};
    td.format = format;
    td.sampleCount = 4;
    td.usage = wgpu::TextureUsage::RenderAttachment;
    canvas = gpu.device.CreateTexture(&td).CreateView();
    const float u[4] = {float(fbW), float(fbH), 0, 0};
    gpu.device.GetQueue().WriteBuffer(overlayU, 0, u, sizeof u);
  }

  wgpu::ShaderModule module(const char* code) {
    wgpu::ShaderSourceWGSL src;
    src.code = code;
    wgpu::ShaderModuleDescriptor d;
    d.nextInChain = &src;
    return gpu.device.CreateShaderModule(&d);
  }

  void createPipelines() {
    wgpu::SamplerDescriptor sd;
    sd.magFilter = sd.minFilter = wgpu::FilterMode::Linear;
    linear = gpu.device.CreateSampler(&sd);
    {
      wgpu::ShaderModule m = module(kUpscaleWGSL);
      wgpu::ColorTargetState target;
      target.format = format;
      wgpu::FragmentState fs;
      fs.module = m; fs.entryPoint = "fs"; fs.targetCount = 1; fs.targets = &target;
      wgpu::RenderPipelineDescriptor pd;
      pd.vertex.module = m; pd.vertex.entryPoint = "vs";
      pd.fragment = &fs;
      pd.multisample.count = 4;
      upscale = gpu.device.CreateRenderPipeline(&pd);
    }
    {
      wgpu::ShaderModule m = module(kOverlayWGSL);
      wgpu::BlendState blend;
      blend.color.srcFactor = wgpu::BlendFactor::SrcAlpha; blend.color.dstFactor = wgpu::BlendFactor::OneMinusSrcAlpha;
      blend.alpha.srcFactor = wgpu::BlendFactor::One; blend.alpha.dstFactor = wgpu::BlendFactor::OneMinusSrcAlpha;
      wgpu::ColorTargetState target;
      target.format = format; target.blend = &blend;
      wgpu::FragmentState fs;
      fs.module = m; fs.entryPoint = "fs"; fs.targetCount = 1; fs.targets = &target;
      wgpu::VertexAttribute attrs[2];
      attrs[0].format = wgpu::VertexFormat::Float32x2; attrs[0].offset = 0; attrs[0].shaderLocation = 0;
      attrs[1].format = wgpu::VertexFormat::Float32x4; attrs[1].offset = 8; attrs[1].shaderLocation = 1;
      wgpu::VertexBufferLayout vb;
      vb.arrayStride = sizeof(OverlayVertex); vb.attributeCount = 2; vb.attributes = attrs;
      wgpu::RenderPipelineDescriptor pd;
      pd.vertex.module = m; pd.vertex.entryPoint = "vs"; pd.vertex.bufferCount = 1; pd.vertex.buffers = &vb;
      pd.fragment = &fs;
      pd.multisample.count = 4;
      overlay = gpu.device.CreateRenderPipeline(&pd);
      wgpu::BufferDescriptor ud;
      ud.size = 16; ud.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst;
      overlayU = gpu.device.CreateBuffer(&ud);
      wgpu::BindGroupEntry e;
      e.binding = 0; e.buffer = overlayU;
      wgpu::BindGroupDescriptor bd;
      bd.layout = overlay.GetBindGroupLayout(0); bd.entryCount = 1; bd.entries = &e;
      overlayBG = gpu.device.CreateBindGroup(&bd);
    }
    if (gpu.timestamps) {
      wgpu::QuerySetDescriptor qd;
      qd.type = wgpu::QueryType::Timestamp; qd.count = 2;
      qs = gpu.device.CreateQuerySet(&qd);
      wgpu::BufferDescriptor bd;
      bd.size = 16; bd.usage = wgpu::BufferUsage::QueryResolve | wgpu::BufferUsage::CopySrc;
      qResolve = gpu.device.CreateBuffer(&bd);
      for (int i = 0; i < 4; i++) {
        TsRead t;
        wgpu::BufferDescriptor rd;
        rd.size = 16; rd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
        t.buf = gpu.device.CreateBuffer(&rd);
        tsPool.push_back(std::move(t));
      }
    }
  }

  // ---- camera basis and projection to window pixels
  using Basis = topopt::Projection;
  Basis camBasis() const { return topopt::Projection(cam, fbW, fbH, lx(), lz()); }
  static bool project(const Basis& B, const V3& p, double& x, double& y) {
    V3 q;
    if (!B.project(p, q)) return false;
    x = q[0]; y = q[1];
    return true;
  }
  V3 loadPoint() const { return {load.cx * lx(), load.cy, load.cz * lz()}; }

  // ---- shared controls for the load and the selected bridge point
  static constexpr Color axisColors[3] = {{0.82f, 0.27f, 0.24f, 1}, {0.23f, 0.60f, 0.29f, 1}, {0.16f, 0.47f, 0.84f, 1}};
  static constexpr Color planeColors[3] = {{0.07f, 0.57f, 0.61f, 1}, {0.57f, 0.34f, 0.74f, 1}, {0.82f, 0.55f, 0.05f, 1}};
  using Gizmo = app::DragGizmo;
  using Axis = Gizmo::Axis;
  using FbHandle = app::DragHandle;
  double ui() const { return std::max(1.0, fbH / 720.0); }
  Gizmo gizmoGeom(const V3& p) const {
    return app::dragGizmo(camBasis(), p, drag.handle >= 0 ? drag.p0 : p, bool(fb), ui());
  }
  Gizmo gizmoGeom() const { return gizmoGeom(loadPoint()); }
  std::vector<FbHandle> fbHandles(const Basis& B) const { return app::bridgeHandles(B, fb->cfg); }

  void buildFootbridgeUI(Shapes& sh) const {
    const Basis B = camBasis();
    const double s = ui();
    auto pt = [&](const V3& p, double& x, double& y) { return project(B, p, x, y); };
    // Adjacent segments share an edge, so the translucent centerline has no seams.
    std::vector<V3> path(fb->samples.size());
    for (size_t i = 0; i < path.size(); i++) B.project(fb->samples[i], path[i]);
    for (int pass = 0; pass < 2; pass++) {
      Shapes::Edge last{};
      for (size_t i = 0; i < path.size(); i++) {
        const V3& p = path[i];
        if (!p[2]) continue;
        const bool connected = i && path[i - 1][2];
        const auto& a = connected ? path[i - 1] : p;
        const auto& b = i + 1 < path.size() && path[i + 1][2] ? path[i + 1] : p;
        const auto edge = Shapes::edge(p[0], p[1], b[0] - a[0], b[1] - a[1], (pass ? 2.2 : 4.6) * s);
        if (connected) sh.strip(last, edge, pass ? Color{0.10f, 0.38f, 0.78f, 0.9f} : Color{1, 1, 1, 0.72f});
        last = edge;
      }
    }
    const double marker = std::clamp(fbH / 300.0, 0.65, s);
    for (size_t i : {size_t(0), fb->cfg.points.size() - 1}) {  // fixed ends
      double x, y;
      if (pt(fb->cfg.points[i], x, y)) { sh.disc(x, y, 5 * marker, {0.37f, 0.38f, 0.42f, 1}); sh.disc(x, y, 3.5 * marker, {0.92f, 0.93f, 0.94f, 1}); }
    }
    std::vector<FbHandle> hs = fbHandles(B);
    for (const auto& h : hs) if (h.id == selected) drawControls(sh, gizmoGeom(h.p));
    std::sort(hs.begin(), hs.end(), [this](const FbHandle& a, const FbHandle& b) {
      return (a.id == selected ? 0 : a.z) > (b.id == selected ? 0 : b.z);
    });
    for (const FbHandle& h : hs) {
      const bool box = h.id == 100;
      const bool active = drag.handle == h.id, hov = drag.handle == idle && hover == h.id;
      const Color accent = box ? Color{0.90f, 0.38f, 0.09f, 1} : Color{0.16f, 0.47f, 0.84f, 1};
      const double r = (8 + (active ? 2 : hov ? 1.2 : 0)) * marker;
      if (active || hov) sh.disc(h.x, h.y, r + (active ? 6 : 4) * marker, {accent.r, accent.g, accent.b, active ? 0.35f : 0.22f});
      sh.disc(h.x, h.y, r + 1.5 * marker, active ? Color{1, 1, 1, 1} : (box ? Color{0.76f, 0.30f, 0.06f, 1} : Color{0.11f, 0.11f, 0.12f, 1}));
      sh.disc(h.x, h.y, r, active ? accent : (box ? Color{1, 0.96f, 0.92f, 1} : Color{1, 1, 1, 1}));
    }
  }
  void drawControls(Shapes& sh, const Gizmo& G) const {
    const double s = std::min(ui(), G.size / 28);
    const int active = drag.handle == idle ? (hover < 0 ? -1 : hoverMode) : drag.axis;
    for (int n = 0; n < 3; n++) {
      const auto& p = G.planes[n];
      if (!p.vis) continue;
      const bool on = active == 4 + n;
      const Color c = on ? planeColors[n] : Color{0.27f, 0.33f, 0.42f, float(p.vis)};
      Color fill = c; fill.a *= on ? (drag.handle >= 0 ? 0.78f : 0.56f) : 0.18f;
      const double x[] = {p.x + p.dx, p.x + p.ex, p.x - p.dx, p.x - p.ex};
      const double y[] = {p.y + p.dy, p.y + p.ey, p.y - p.dy, p.y - p.ey};
      sh.tri(x[0], y[0], x[1], y[1], x[2], y[2], fill);
      sh.tri(x[0], y[0], x[2], y[2], x[3], y[3], fill);
      for (int pass = 0; pass < 2; pass++) for (int i = 0; i < 4; i++) {
        const int j = (i + 1) % 4;
        sh.line(x[i], y[i], x[j], y[j], (pass ? (on ? 2.4 : 1.6) : 4) * s, pass ? c : Color{1, 1, 1, c.a * 0.9f});
      }
    }
    int order[3] = {0, 1, 2};
    std::sort(order, order + 3, [&](int a, int b) { return (a == active ? 2 : G.axes[a].vis) < (b == active ? 2 : G.axes[b].vis); });
    for (int pass = 0; pass < 2; pass++) {  // white outlines first, so the handles stay readable over the structure
      for (int a : order) {
        const Axis& ax = G.axes[a];
        const bool on = active == a || (active >= 4 && active - 4 != a);
        if (!on && ax.vis < 0.3) continue;
        const double head = std::min(12 * s, G.size / 3), w = (on ? 0.625 : 0.5) * head, lw = (on ? 4 : 3) * s;
        const double bx = ax.tipX - ax.ux * head, by = ax.tipY - ax.uy * head;
        const double sx = G.cx + ax.ux * 10 * s, sy = G.cy + ax.uy * 10 * s;
        Color c = pass == 0 ? Color{1, 1, 1, 0.9f} : axisColors[a];
        if (!on) c.a *= float(ax.vis) * (active >= 4 ? 0.45f : 1);
        const double grow = pass == 0 ? 1.5 * s : 0;
        sh.line(sx, sy, bx, by, lw + 2 * grow, c);
        sh.tri(ax.tipX + ax.ux * grow * 2, ax.tipY + ax.uy * grow * 2, bx - ax.uy * (w + grow) - ax.ux * grow, by + ax.ux * (w + grow) - ax.uy * grow,
               bx + ax.uy * (w + grow) - ax.ux * grow, by - ax.ux * (w + grow) - ax.uy * grow, c);
      }
    }
  }
  void buildGizmo(Shapes& sh) const {
    if (!solver || !solver->ready()) return;
    sh.v.reserve(fb ? 2048 : 640);
    if (fb) { buildFootbridgeUI(sh); return; }
    const Gizmo G = gizmoGeom();
    if (!G.depth) return;
    drawControls(sh, G);
    const int active = activeHandle();
    const double s = ui();
    const double r = (active == 3 ? 10 : 8) * s;
    sh.disc(G.cx, G.cy, r + 2 * s, {0.11f, 0.11f, 0.12f, 1});
    sh.disc(G.cx, G.cy, r, {1, 1, 1, active == 3 ? 1.0f : 0.92f});
  }
  // ---- input
  // Use the position that came with the event. Polling the window server on
  // every move can skip over the press when multiple events arrive together.
  int windowW = 1, windowH = 1;
  double cursorX = 0, cursorY = 0;
  void cursorPixels(double& x, double& y) const {
    if (fakeCursor) { x = (*fakeCursor)[0]; y = (*fakeCursor)[1]; return; }
    x = cursorX * fbW / std::max(1, windowW); y = cursorY * fbH / std::max(1, windowH);
  }
  app::DragHit pick(double x, double y) const {
    if (!solver || !solver->ready()) return {};
    return app::pickDrag(camBasis(), loadPoint(), fb ? &fb->cfg : nullptr, selected, x, y, ui());
  }
  void onMouseButton(int button, int action) {
    if (button != GLFW_MOUSE_BUTTON_LEFT) return;
    if (action == GLFW_RELEASE) {
      if (drag.handle != idle) { onCursor(); drag = {}; onCursor(); }
      return;
    }
    cursorPixels(drag.m0x, drag.m0y);
    drag.lastX = drag.m0x; drag.lastY = drag.m0y;
    const auto hit = pick(drag.m0x, drag.m0y);
    drag.handle = hit.handle; drag.p0 = hit.p;
    drag.axis = fb && hit.axis == 3 ? 2 : hit.axis;
    selected = fb ? hit.handle : -1;
  }
  void onCursor() {
    double x, y;
    cursorPixels(x, y);
    if (drag.handle == idle) {
      const auto hit = pick(x, y);
      hover = hit.handle; hoverMode = hit.axis;
      if (fb && hover >= 0) selected = hover;
    } else if (drag.handle == -1) {
      const double s = 3.2 / fbW;
      cam.az -= (x - drag.lastX) * s;
      cam.el = std::clamp(cam.el + (y - drag.lastY) * s, -0.3, 1.45);
      drag.lastX = x; drag.lastY = y;
    } else {
      const V3 p = app::dragPosition(camBasis(), drag.p0, drag.axis, x - drag.m0x, y - drag.m0y);
      if (fb) pendingFB |= fb->move(drag.handle == 100 ? -1 : drag.handle - 10, p, grid);
      else pendingLoad |= app::moveLoad(load, p, grid);
    }
  }
  void onScroll(double dy) {
    if (drag.handle != idle) return;
    cam.dist = std::clamp(cam.dist * std::exp(-dy * 0.1), 1.4, 8.0);
    onCursor();
  }
  void onKey(int key) {
    if (key == GLFW_KEY_ESCAPE) glfwSetWindowShouldClose(window, 1);
    else if (args.replayStride) return;
    else if (key == GLFW_KEY_SPACE) running = !running;
    else if (key == GLFW_KEY_R) startScene(scene);
    else if (key >= GLFW_KEY_1 && key <= GLFW_KEY_4) startScene(&app::scenes()[size_t(key - GLFW_KEY_1)]);
    else if (key == GLFW_KEY_G) {
      const uint32_t sizes[] = {64, 128, 192, 256};
      size_t i = 0;
      while (i < 4 && sizes[i] != n) i++;
      n = sizes[(i + 1) % 4];
      createSolver();
    } else if (key == GLFW_KEY_L) { classic = !classic; createRenderer(); }
  }

  bool frame() {  // true after presenting a frame with the solver ready
    wgpu::SurfaceTexture st;
    surface.GetCurrentTexture(&st);
    // Acquiring a frame can wait for a refresh. Sample the mouse
    // after this wait, before encoding any work for that frame.
    glfwPollEvents();
    const bool resized = updateSize();
    const bool valid = st.status == wgpu::SurfaceGetCurrentTextureStatus::SuccessOptimal ||
                       st.status == wgpu::SurfaceGetCurrentTextureStatus::SuccessSuboptimal;
    if (resized || !valid) {
      if (!valid && ++surfaceFailures == 300) std::fprintf(stderr, "the surface gives no texture (status %d); still trying\n", int(st.status));
      st.texture = nullptr;
      configureSurface();
      if (resized) createRenderer();
      return false;
    }
    surfaceFailures = 0;

    gpu.instance.ProcessEvents();
    solver->update();
    for (TsRead& t : tsPool) {
      if (*t.state != 2) continue;
      const int64_t* p = static_cast<const int64_t*>(t.buf.GetConstMappedRange(0, 16));
      const double ms = p ? double(p[1] - p[0]) / 1e6 : 0;
      t.buf.Unmap();
      *t.state = 0;
      if (args.report > 0 || args.replayStride) gpuMs.push_back(ms);
      sched.measured(ms, t.k);
    }
    const bool ready = solver->ready();
    // Keep queued preview work from delaying the first interactive frames.
    if (ready && readyAt < 0) gpu.waitIdle();
    const double now = glfwGetTime();
    if (ready && readyAt < 0) {
      sched.restart();
      needVolume = true;  // init publishes the first design even if the window is paused
      fpsT0 = readyAt = now; frames = updCount = 0; lastFrameT = -1;
      frameMs.clear(); gpuMs.clear(); reportUpdates0 = updates;
    }
    // Consume edits only after acquiring a frame to show them.
    const bool edited = drag.handle >= 0 || pendingLoad || pendingFB;
    if (ready && pendingLoad) { solver->setLoad(load); pendingLoad = false; needVolume = true; }
    if (ready && fb && pendingFB) {  // moved handles: the new regions are evaluated at the start of this frame's update
      fb->rebuild(grid.ny);
      solver->setPrimitives(fb->prims, {.ribbonLoad = true, .totalF = fb->cfg.totalF});
      pendingFB = false; needVolume = true;
    }
    uint32_t kUsed = sched.beginFrame(ready && running, edited);
    wgpu::CommandEncoder enc = gpu.device.CreateCommandEncoder();
    TsRead* ts = nullptr;
    if (qs && ready && running) for (TsRead& t : tsPool) if (*t.state == 0) { ts = &t; break; }
    if (ts) {
      wgpu::PassTimestampWrites tw;
      tw.querySet = qs; tw.beginningOfPassWriteIndex = 0;
      wgpu::ComputePassDescriptor d;
      d.timestampWrites = &tw;
      enc.BeginComputePass(&d).End();
    }
    app::encodeUpdates(*solver, enc, kUsed);
    renderer->setView(cam, load, scene->supports, fb ? fb->viewExtras(activeHandle() == 100) : topopt::ViewExtras{});
    // the volume (display bytes, gradient, bricks, pyramid) is rebuilt only when phi changed; camera-only frames just march
    renderer->encodeToStorage(enc, imageView, wgpu::TextureFormat::RGBA8Unorm, kUsed > 0 || needVolume);
    needVolume = false;
    if (ts) {
      wgpu::PassTimestampWrites tw;
      tw.querySet = qs; tw.endOfPassWriteIndex = 1;
      wgpu::ComputePassDescriptor d;
      d.timestampWrites = &tw;
      enc.BeginComputePass(&d).End();
      enc.ResolveQuerySet(qs, 0, 2, qResolve, 0);
      enc.CopyBufferToBuffer(qResolve, 0, ts->buf, 0, 16);
    }
    Shapes sh;
    buildGizmo(sh);
    if (fakeCursor) {  // show the scripted pointer
      const auto [x, y] = *fakeCursor;
      sh.disc(x, y, 6 * ui(), {1, 1, 1, 1});
      sh.disc(x, y, 4 * ui(), {0.10f, 0.10f, 0.12f, 1});
    }
    if (!sh.v.empty()) {
      const uint64_t bytes = sh.v.size() * sizeof(OverlayVertex);
      if (bytes > overlayCap) {
        wgpu::BufferDescriptor bd;
        bd.size = overlayCap = std::max<uint64_t>(bytes, 1 << 16);
        bd.usage = wgpu::BufferUsage::Vertex | wgpu::BufferUsage::CopyDst;
        overlayVB = gpu.device.CreateBuffer(&bd);
      }
      gpu.device.GetQueue().WriteBuffer(overlayVB, 0, sh.v.data(), bytes);
    }
    {
      wgpu::RenderPassColorAttachment ca;
      ca.view = canvas;
      ca.resolveTarget = st.texture.CreateView();
      ca.loadOp = wgpu::LoadOp::Clear; ca.storeOp = wgpu::StoreOp::Discard;
      ca.clearValue = {0, 0, 0, 1};
      wgpu::RenderPassDescriptor rd;
      rd.colorAttachmentCount = 1; rd.colorAttachments = &ca;
      wgpu::RenderPassEncoder p = enc.BeginRenderPass(&rd);
      p.SetPipeline(upscale); p.SetBindGroup(0, upscaleBG); p.Draw(3);
      if (!sh.v.empty()) {
        p.SetPipeline(overlay); p.SetBindGroup(0, overlayBG);
        p.SetVertexBuffer(0, overlayVB, 0, sh.v.size() * sizeof(OverlayVertex));
        p.Draw(uint32_t(sh.v.size()));
      }
      p.End();
    }
    wgpu::CommandBuffer cb = enc.Finish();
    gpu.device.GetQueue().Submit(1, &cb);
    if (ts) {
      ts->k = kUsed;
      *ts->state = 1;
      std::shared_ptr<int> state = ts->state;
      ts->buf.MapAsync(wgpu::MapMode::Read, 0, 16, wgpu::CallbackMode::AllowProcessEvents,
                       [state](wgpu::MapAsyncStatus s, wgpu::StringView) { *state = s == wgpu::MapAsyncStatus::Success ? 2 : 0; });
    }
    surface.Present();

    frames++; updates += kUsed; updCount += kUsed;
    const double tEnd = glfwGetTime();
    if (readyAt >= 0 && (args.report > 0 || args.replayStride)) { if (lastFrameT >= 0) frameMs.push_back((tEnd - lastFrameT) * 1000); lastFrameT = tEnd; }
    if (tEnd - fpsT0 > 0.5) {
      const double dt = tEnd - fpsT0;
      fps = frames / dt; updRate = updCount / dt;
      frames = 0; updCount = 0; fpsT0 = tEnd;
      solver->requestStats();
      char title[256];
      const topopt::Stats& s = solver->stats();
      if (!ready) std::snprintf(title, sizeof title, "topopt - %s %ux%ux%u - setting up...", scene->name.c_str(), grid.nx, grid.ny, grid.nz);
      else std::snprintf(title, sizeof title, "topopt - %s %ux%ux%u - %s%.0f frames/s, %.0f updates/s, update %llu, %.1f%% material", scene->name.c_str(), grid.nx,
                         grid.ny, grid.nz, running ? "" : "paused, ", fps, updRate, (unsigned long long)updates, 100 * s.volFrac);
      glfwSetWindowTitle(window, title);
    }
    return ready;
  }

  std::array<double, 2> grabPoint(const Gesture& g) {
    if (g.handle < 0) return {fbW * (g.dx > 0 ? 0.15 : 0.85), fbH * (g.dy > 0 ? 0.08 : 0.92)};
    V3 point = loadPoint();
    if (fb) {
      // Approach the dot first to reveal its controls.
      for (const auto& h : fbHandles(camBasis())) if (h.id == g.handle) {
        point = h.p;
        fakeCursor = {h.x, h.y};
        onCursor();
      }
    }
    const Gizmo G = gizmoGeom(point);
    const int mode = fb ? g.mode : g.handle;
    if (mode == 3) return {G.cx, G.cy};
    if (mode >= 4) {
      const auto& square = G.planes[mode - 4];
      return {square.x, square.y};
    }
    const Axis& a = G.axes[mode];
    return {G.cx + 0.8 * (a.tipX - G.cx), G.cy + 0.8 * (a.tipY - G.cy)};
  }

  // Only the cursor is synthetic: picking, constraints and applying edits all run normally.
  bool replay() {
    const int f = int(frameMs.size()) * args.replayStride;
    for (Gesture& g : gestures) {
      const int elapsed = f - g.start;
      if (elapsed < 0 || elapsed > g.duration) continue;
      if (elapsed == 0) {
        fakeCursor = grabPoint(g);
        onCursor();
        onMouseButton(GLFW_MOUSE_BUTTON_LEFT, GLFW_PRESS);
        if (hover != g.handle || drag.handle != g.handle || (fb && g.handle >= 0 && hoverMode != g.mode))
          throw std::runtime_error(std::string(g.name) + ": missed handle");
        continue;
      }
      const double t = double(elapsed) / g.duration;
      const double s = t * t * (3 - 2 * t) * (g.handle < 0 ? fbW / 1280.0 : fbH / 720.0);
      fakeCursor = {drag.m0x + s * g.dx, drag.m0y + s * g.dy};
      onCursor();
      if (elapsed == g.duration) {
        if (g.handle < 0) g.end = {cam.az, cam.el, cam.dist};
        else if (!fb) g.end = loadPoint();
        else for (const auto& h : fbHandles(camBasis())) if (h.id == g.handle) g.end = h.p;
        if (g.handle >= 0 && g.end == drag.p0)
          throw std::runtime_error(std::string(g.name) + ": handle did not move");
        if (g.handle >= 0) for (int i = 0; i < 3; i++)
          if ((drag.axis < 3 ? i != drag.axis : i == drag.axis - 4) && g.end[i] != drag.p0[i])
            throw std::runtime_error(std::string(g.name) + ": drift on locked axis");
        onMouseButton(GLFW_MOUSE_BUTTON_LEFT, GLFW_RELEASE);
        fakeCursor.reset();
        hover = -1;
      }
    }
    const int end = gestures.back().start + gestures.back().duration + 240;
    if (f == end - 60) solver->requestStats();
    return f >= end;
  }

  void checkReplay() const {
    for (const auto& g : gestures) {
      // frameMs[0] is the interval from frame 0 to 1. A move after frame f shows on f+1.
      const auto first = frameMs.begin() + g.start / args.replayStride + 1;
      const auto last = first + g.duration / args.replayStride;
      std::printf("  %-18s %s (%.3f, %.3f, %.3f), max frame interval %.2f ms\n", g.name,
                  g.handle < 0 ? "camera" : "xyz", g.end[0], g.end[1], g.end[2], *std::max_element(first, last));
    }
    const auto& st = solver->stats();
    if (!updates || !solver->statsSerial() || !std::isfinite(st.J) || !(st.volFrac > 0.005 && st.volFrac < 0.6))
      throw std::runtime_error("implausible solver statistics");
    std::printf("%s %s passed: %llu updates, sampled J %.4f, %.2f%% material\n",
                args.replayStride == 1 ? "replay" : "selftest", scene->key.c_str(),
                (unsigned long long)updates, st.J, 100 * st.volFrac);
  }

  void report() const {
    auto pct = [](std::vector<double> v, double q) { if (v.empty()) return 0.0; std::sort(v.begin(), v.end()); return v[std::min(v.size() - 1, size_t(q * double(v.size())))]; };
    const double span = lastFrameT - readyAt;
    double sum = 0;
    for (double m : frameMs) sum += m;
    const GLFWvidmode* vm = glfwGetVideoMode(glfwGetPrimaryMonitor());
    std::printf("pacing: %s %ux%ux%u, window %ux%u (render %ux%u), display %dx%d @ %d Hz (%s), %s\n", scene->key.c_str(), grid.nx, grid.ny, grid.nz, fbW, fbH, rW, rH,
                vm ? vm->width : 0, vm ? vm->height : 0, vm ? vm->refreshRate : 0, glfwGetPlatform() == GLFW_PLATFORM_WAYLAND ? "Wayland" : "X11",
                gpu.adapterName.c_str());
    std::printf("  %.1f s after init: %zu frames = %.1f frames/s, %llu updates = %.1f updates/s (%.2f per frame)\n", span, frameMs.size(),
                frameMs.empty() ? 0.0 : 1000.0 * double(frameMs.size()) / sum, (unsigned long long)(updates - reportUpdates0),
                double(updates - reportUpdates0) / std::max(1e-9, span), double(updates - reportUpdates0) / std::max<size_t>(1, frameMs.size()));
    std::printf("  frame interval ms: median %.2f, p95 %.2f, p99 %.2f, max %.2f\n", pct(frameMs, 0.5), pct(frameMs, 0.95), pct(frameMs, 0.99), pct(frameMs, 1.0));
    std::printf("  GPU ms per frame (updates + render, timestamp queries): median %.2f, p95 %.2f, min %.2f (%zu samples); scheduler: %.2f ms/update estimated, budget %.1f ms\n",
                pct(gpuMs, 0.5), pct(gpuMs, 0.95), pct(gpuMs, 0.0), gpuMs.size(), sched.cEst, sched.budget);
  }
};

int run(const Args& args) {
  App app;
  app.args = args;
  app.scene = app::findScene(app.args.scene);
  if (!app.scene) { std::fprintf(stderr, "unknown scene %s\n", app.args.scene.c_str()); return 2; }
  if (args.replayStride) app.gestures = session(args.scene);
  app.n = app.args.n;
  app.cam.az = 0.75; app.cam.fov = 32;
  glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
  if (args.replayStride) glfwWindowHint(GLFW_RESIZABLE, GLFW_FALSE);
  GLFWmonitor* monitor = app.args.fullscreen ? glfwGetPrimaryMonitor() : nullptr;
  if (monitor) { const GLFWvidmode* vm = glfwGetVideoMode(monitor); app.args.width = uint32_t(vm->width); app.args.height = uint32_t(vm->height); }
  app.window = glfwCreateWindow(int(app.args.width), int(app.args.height), "topopt", monitor, nullptr);
  if (!app.window) throw std::runtime_error("cannot create a window");
  wgpu::Instance instance = app::createInstance();
  app.surface = createSurface(instance, app.window);
  if (!app.surface) throw std::runtime_error("cannot create a WebGPU surface for the window");
  app.gpu = app::createGpu({.instance = instance, .compatibleSurface = app.surface, .verbose = true});
  wgpu::SurfaceCapabilities caps;
  app.surface.GetCapabilities(app.gpu.adapter, &caps);
  const auto end = caps.presentModes + caps.presentModeCount;
  if (std::find(caps.presentModes, end, app.args.present) == end) {
    std::fprintf(stderr, "requested present mode unavailable on this surface, using fifo\n");
    app.args.present = wgpu::PresentMode::Fifo;
  }
  app.format = wgpu::TextureFormat::Undefined;
  for (size_t i = 0; i < caps.formatCount; i++)  // the renderer writes display-encoded values: a non-sRGB format
    if (caps.formats[i] == wgpu::TextureFormat::BGRA8Unorm || caps.formats[i] == wgpu::TextureFormat::RGBA8Unorm) { app.format = caps.formats[i]; break; }
  if (app.format == wgpu::TextureFormat::Undefined) throw std::runtime_error("the surface offers no 8-bit unorm format");
  app.createPipelines();
  app.updateSize();
  app.configureSurface();

  glfwSetWindowUserPointer(app.window, &app);
  if (args.replayStride) glfwSetInputMode(app.window, GLFW_CURSOR, GLFW_CURSOR_HIDDEN);
  else {
    glfwGetWindowSize(app.window, &app.windowW, &app.windowH);
    glfwGetCursorPos(app.window, &app.cursorX, &app.cursorY);
    glfwSetWindowSizeCallback(app.window, [](GLFWwindow* w, int width, int height) {
      auto* a = static_cast<App*>(glfwGetWindowUserPointer(w));
      a->windowW = width; a->windowH = height; a->drag = {}; a->hover = a->selected = -1;
    });
    glfwSetWindowFocusCallback(app.window, [](GLFWwindow* w, int focused) {
      auto* a = static_cast<App*>(glfwGetWindowUserPointer(w));
      if (!focused) { a->drag = {}; a->hover = a->selected = -1; }
    });
    glfwSetCursorEnterCallback(app.window, [](GLFWwindow* w, int entered) {
      auto* a = static_cast<App*>(glfwGetWindowUserPointer(w));
      if (entered) glfwGetCursorPos(w, &a->cursorX, &a->cursorY);
      else a->hover = -1;
    });
    glfwSetMouseButtonCallback(app.window, [](GLFWwindow* w, int b, int action, int) { static_cast<App*>(glfwGetWindowUserPointer(w))->onMouseButton(b, action); });
    glfwSetCursorPosCallback(app.window, [](GLFWwindow* w, double x, double y) {
      auto* a = static_cast<App*>(glfwGetWindowUserPointer(w));
      a->cursorX = x; a->cursorY = y; a->onCursor();
    });
    glfwSetScrollCallback(app.window, [](GLFWwindow* w, double, double dy) { static_cast<App*>(glfwGetWindowUserPointer(w))->onScroll(dy); });
  }
  glfwSetKeyCallback(app.window, [](GLFWwindow* w, int key, int, int action, int) { if (action == GLFW_PRESS) static_cast<App*>(glfwGetWindowUserPointer(w))->onKey(key); });

  app.createSolver();
  app.fpsT0 = glfwGetTime();
  bool complete = false;
  while (!glfwWindowShouldClose(app.window)) {
    if (!app.frame()) continue;
    if (args.replayStride) {
      if (app.replay()) { complete = true; break; }
    } else if (args.report > 0 && glfwGetTime() - app.readyAt >= args.report) break;
    else if (!app.running && args.report <= 0) glfwWaitEventsTimeout(0.5);
  }
  if (complete) app.checkReplay();
  if (args.report > 0 || args.replayStride == 1) app.report();
  // everything that lives on the GPU goes before the window and its display connection (App's destructor)
  app.gpu.waitIdle();
  app.renderer.reset();
  app.solver.reset();
  app.surface.Unconfigure();
  glfwSetWindowUserPointer(app.window, nullptr);
  return args.replayStride && !complete ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  const Args args = parse(argc, argv);
  if (args.platform == "x11") glfwInitHint(GLFW_PLATFORM, GLFW_PLATFORM_X11);
  else if (args.platform == "wayland") glfwInitHint(GLFW_PLATFORM, GLFW_PLATFORM_WAYLAND);
  if (!glfwInit()) { std::fprintf(stderr, "cannot initialize GLFW (no display?)\n"); return 1; }
  int rc = 1;
  try {
    rc = run(args);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
  }
  glfwTerminate();
  return rc;
}
