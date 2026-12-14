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

  // A centre grab slides a spline point sideways or a load over the deck.
  // The other scenes follow the pointer in the view plane.
  int dragAxis(int axis) const {
    if (axis != 3) return axis;
    return footbridge ? 2 : (deckThickness > 0 ? 5 : 3);
  }
  bool moveLoad(topopt::Load& ld, const Vec3& point, const topopt::Grid& grid) const;
  void applyLoad(topopt::Solver& solver, topopt::Load ld) const;
};

inline std::vector<topopt::Support> wallMounts(double bottom, double height, double depth) {
  std::vector<topopt::Support> mounts;
  for (double y : {bottom, 1 - bottom - height})
    for (double z : {0., 1 - depth}) mounts.push_back({{0, y, z, 0, y + height, z + depth}});
  return mounts;
}

// Scenes for a domain of Lx x 1 x Lz (2 x 1 x 1 for the 2n x n x n grids).
inline const std::vector<Scene>& scenes(double Lx = 2, double Lz = 1) {
  static std::vector<Scene> all;
  static double forLx = 0, forLz = 0;
  if (!all.empty() && forLx == Lx && forLz == Lz) return all;
  forLx = Lx; forLz = Lz;
  auto cam = [](double az, double el, double dist) { topopt::Camera c; c.az = az; c.el = el; c.dist = dist; c.fov = 32; return c; };
  const FootbridgeConfig fb = defaultFootbridgeConfig(Lx, Lz);
  all = {
      {"base", "Robot link", false, wallMounts(0.09, 0.16, 0.145),
       {0.90, 0.54, 0.5, 0.048, 0.26, 1}, 0.24, 56, 0, cam(0.53, 0.24, 2.94)},
      {"corners", "Four supports", false, wallMounts(0, 0.18, 0.18),
       {0.90, 0.54, 0.5, 0.075, 0.25, 1}, 0.22, 60, 0, cam(0.71, 0.31, 3.05)},
      {"deck", "Bridge deck", false,
       {{{0.124, 0, 0.408, 0.216, 0, 0.592}}, {{0.784, 0, 0.408, 0.876, 0, 0.592}}},
       {0.5, 0.91, 0.5, 0.16, 0.32, 0.51, 0.49}, 0.13, 50, 1.0 / 64, cam(0.57, 0.28, 3.35)},
      {"footbridge", "Spline bridge", true, fb.supports, {}, fb.gamma, fb.volPenalty, 0, fb.cam},
  };
  return all;
}

inline const Scene* findScene(const std::string& key) {
  for (const Scene& s : scenes()) if (s.key == key) return &s;
  return nullptr;
}

// The robot's handle is the centre of its wrist. Leave room for the bearing
// at the free end and enough travel to reach past the fixed mounting eyes.
inline bool Scene::moveLoad(topopt::Load& ld, const Vec3& point, const topopt::Grid& grid) const {
  const bool arm = key == "base";
  const double rx = arm ? 0.08 : ld.w / 2;
  const double rz = arm ? 0.15 : (ld.wz < 0 ? rx * grid.lx() / grid.lz() : ld.wz / 2);
  const double x = std::clamp(point[0] / grid.lx(), arm ? 0.31 : rx, 1 - rx);
  const double y = std::clamp(point[1], arm ? 0.16 : 0.02, arm ? 0.84 : 1.0);
  const double z = std::clamp(point[2] / grid.lz(), rz, 1 - rz);
  if (ld.cx == x && ld.cy == y && ld.cz == z) return false;
  ld.cx = x; ld.cy = y; ld.cz = z;
  return true;
}

inline void Scene::applyLoad(topopt::Solver& solver, topopt::Load ld) const {
  if (key == "base") {
    using P = topopt::Primitive;
    using enum P::Kind;
    using enum P::Role;
    const auto g = solver.grid();
    const double x = ld.cx * g.lx(), y = ld.cy, z = ld.cz * g.lz(), depth = g.lz();
    const double half = (ld.wz / 2 + 0.012) * depth;
    // Cut the fork and the two flat faces of the wrist from round stock.
    // Through bores stay open even when a new brace grows across the pin.
    const P parts[] = {
        {Capsule, Solid, {0.12, 0.17, 0}, {0.12, 0.17, depth}, 0.15},
        {Capsule, Solid, {0.12, 0.83, 0}, {0.12, 0.83, depth}, 0.15},
        {Box, Void, {0, 0, 0.175 * depth}, {0.30, 1, 0.825 * depth}},
        {Capsule, Void, {0.12, 0.17, 0}, {0.12, 0.17, depth}, 0.085},
        {Capsule, Void, {0.12, 0.83, 0}, {0.12, 0.83, depth}, 0.085},
        {Capsule, Solid, {x, y, z - half}, {x, y, z + half}, 0.156},
        {Box, Void, {x - 0.166, y - 0.166, 0}, {g.lx(), y + 0.166, z - half}},
        {Box, Void, {x - 0.166, y - 0.166, z + half}, {g.lx(), y + 0.166, depth}},
        {Capsule, Void, {x, y, 0}, {x, y, depth}, 0.085}};
    solver.setPrimitives(parts, {.ribbonLoad = false});
    ld.cy -= 0.11;  // downward load on the lower wall of the wrist
  }
  solver.setLoad(ld);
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
    scene.applyLoad(solver, load);
  }
  solver.init();
}

}  // namespace app
