// The demo scenes (as on the web page), shared by the frontends. Normalized coordinates, y up.
#pragma once

#include "common/footbridge.h"
#include "topopt/topopt.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <vector>

namespace app {

struct Scene {
  std::string key, name;
  bool footbridge = false;  // the deck is a spline ribbon with a distributed load (see common/footbridge.h)
  std::vector<topopt::Support> supports;
  topopt::Load load;        // patch load (not used by the footbridge)
  double gamma = 0.35;      // perimeter weight tuned for the scene
  double volPenalty = 36;
  double deckThickness = 0; // depth below a load on the upper surface, in domain units
  topopt::Camera cam;       // start view
};

inline std::vector<topopt::Support> corners4(std::array<double, 6> (*f)(bool, bool)) {
  std::vector<topopt::Support> v;
  for (int k = 0; k < 4; k++) v.push_back({f(k >> 1, k & 1)});
  return v;
}

// Scenes for a domain of Lx x 1 x Lz (2 x 1 x 1 for the 2n x n x n grids).
inline const std::vector<Scene>& scenes(double Lx = 2, double Lz = 1) {
  static std::vector<Scene> all;
  static double forLx = 0, forLz = 0;
  if (!all.empty() && forLx == Lx && forLz == Lz) return all;
  forLx = Lx; forLz = Lz;
  auto cam = [](double el, double dist) { topopt::Camera c; c.az = 0.75; c.el = el; c.dist = dist; c.fov = 32; return c; };
  const FootbridgeConfig fb = defaultFootbridgeConfig(Lx, Lz);
  all = {
      {"base", "Cantilever", false, {{{0, 0, 0, 0, 1, 1}}}, {0.92, 0.5, 0.5, 0.06, -1, 1}, 0.43, 36, 0, cam(0.36, 3.1)},
      {"corners", "Four corner supports", false,
       corners4([](bool a, bool b) { return std::array<double, 6>{0, a ? 0.82 : 0, b ? 0.82 : 0, 0, a ? 1 : 0.18, b ? 1 : 0.18}; }),
       {0.92, 0.5, 0.5, 0.06, -1, 1}, 0.18, 36, 0, cam(0.36, 3.1)},
      {"deck", "Bridge deck", false,
       corners4([](bool a, bool b) { return std::array<double, 6>{a ? 0.95 : 0, 0, b ? 0.9 : 0, a ? 1 : 0.05, 0, b ? 1 : 0.1}; }),
       {0.5, 1, 0.5, 0.96, 0.96, 1}, 0.14, 36, 1.0 / 64, cam(0.30, 3.8)},
      {"footbridge", "Footbridge", true, fb.supports, {}, fb.gamma, fb.volPenalty, 0, fb.cam},
  };
  return all;
}

inline const Scene* findScene(const std::string& key) {
  for (const Scene& s : scenes()) if (s.key == key) return &s;
  return nullptr;
}

// Keep the whole force patch inside the design domain, also on deep sweeps.
inline bool moveLoad(topopt::Load& load, const Vec3& point, const topopt::Grid& grid) {
  const double rx = load.w / 2;
  const double rz = load.wz < 0 ? rx * grid.lx() / grid.lz() : load.wz / 2;
  const double x = std::clamp(point[0] / grid.lx(), rx, 1 - rx);
  const double y = std::clamp(point[1], 0.02, 1.0);
  const double z = std::clamp(point[2] / grid.lz(), rz, 1 - rz);
  if (load.cx == x && load.cy == y && load.cz == z) return false;
  load.cx = x; load.cy = y; load.cz = z;
  return true;
}

// Frontends can override these defaults before starting a scene.
inline topopt::SolverParams& demoOptions() {
  static auto options = [] {
    topopt::SolverParams p;
    p.coarseStart = 120;
    p.designStep = 1.25;
    p.coarseOnMove = 32;
    p.coarseVoidStrip = 4;
    p.followLoad = true;
    p.deferShow = true;
    p.sparse = true;
    p.sparsePhiTol = 0.01;
    p.stateEvery = 3;
    return p;
  }();
  return options;
}

inline topopt::SolverParams solverParams(const Scene& sc, uint32_t ny) {
  auto p = demoOptions();
  p.gamma = sc.gamma;
  p.volPenalty = sc.volPenalty;
  if (sc.deckThickness > 0) {
    p.loadPad = std::max(2, int(std::round(sc.deckThickness * ny)));
    p.surfacePad = true;
  }
  return p;
}

// The footbridge while it is being edited: control points and clearance box, with the derived geometry.
struct FootbridgeState {
  FootbridgeConfig cfg;
  std::vector<Vec3> samples;  // deck centerline
  std::vector<topopt::LoadArrow> arrows;
  std::vector<topopt::Primitive> prims;
  void rebuild(uint32_t ny) {
    FootbridgePrimitives b = buildFootbridgePrimitives(cfg, ny);
    prims = std::move(b.prims);
    samples = std::move(b.samples);
    arrows = std::move(b.arrows);
  }
  // Return whether the solver needs a new mask. Keep drawing the box
  // while it is parked outside the domain (negative handle index).
  bool move(int index, const Vec3& p, const topopt::Grid& grid) {
    if (index < 0) {
      auto& b = cfg.clearBox;
      const Vec3 old{b.cx, b.cy, b.cz};
      auto inside = [&] { return b.lo()[2] < grid.lz() && b.hi()[2] > 0; };
      const bool wasInside = inside();
      b.cx = std::clamp(p[0], 0.25, grid.lx() - 0.25);
      b.cy = std::clamp(p[1], b.sy / 2, 0.75);
      b.cz = std::clamp(p[2], -0.55, grid.lz() + 0.75);
      return (wasInside || inside()) && old != Vec3{b.cx, b.cy, b.cz};
    }
    // Keep the span ordered, including after dragging past the next handle.
    const size_t i = size_t(index);
    if (!i || i + 1 >= cfg.points.size()) return false;
    const Vec3 old = cfg.points[i];
    const double gap = 0.08 * grid.lx();
    cfg.points[i] = {std::clamp(p[0], cfg.points[i - 1][0] + gap, cfg.points[i + 1][0] - gap),
                     std::clamp(p[1], 0.24, 0.98), std::clamp(p[2], 0.16, grid.lz() - 0.16)};
    return old != cfg.points[i];
  }
  topopt::ViewExtras viewExtras(bool highlight) const {
    topopt::ViewExtras e;
    e.loadArrows = false;
    e.arrows = arrows;
    if (cfg.clearBox.enabled) e.clearBox = topopt::ViewExtras::Box{cfg.clearBox.lo(), cfg.clearBox.hi(), highlight};
    return e;
  }
};

// Switching scenes reuses the solver's buffers and compiled pipelines.
inline void startScene(topopt::Solver& solver, const Scene& scene, topopt::Load& load, std::optional<FootbridgeState>& fb) {
  solver.setParams(solverParams(scene, solver.grid().ny));
  solver.setScene(scene.supports);
  load = scene.load;
  if (scene.footbridge) {
    const auto grid = solver.grid();
    fb.emplace();
    fb->cfg = defaultFootbridgeConfig(grid.lx(), grid.lz());
    fb->rebuild(grid.ny);
    solver.setPrimitives(fb->prims, {.ribbonLoad = true, .totalF = fb->cfg.totalF});
  } else {
    fb.reset();
    solver.clearRegions();
    solver.setLoad(load);
  }
  solver.init();
}

}  // namespace app
