#include "common/footbridge.h"

#include <algorithm>
#include <cmath>

namespace app {

FootbridgeConfig defaultFootbridgeConfig(double Lx, double Lz) {
  FootbridgeConfig c;
  // four small corner footings, aligned to the corners of the coarsest multigrid level
  for (const std::array<double, 6>& r : {std::array<double, 6>{0, 0, 0, 0.05, 0, 0.10}, {0, 0, 0.90, 0.05, 0, 1}, {0.95, 0, 0, 1, 0, 0.10}, {0.95, 0, 0.90, 1, 0, 1}})
    c.supports.push_back({r});
  c.points = {{0.02, 0.94, 0.5 * Lz}, {0.50, 0.94, 0.5 * Lz}, {1.00, 0.94, 0.5 * Lz}, {1.50, 0.94, 0.5 * Lz}, {Lx - 0.02, 0.94, 0.5 * Lz}};
  // a wide clearance envelope parked in front of the bridge, ready to be pushed under it
  c.clearBox = {true, 0.5 * Lx, 0.39, Lz + 0.44, 0.96, 0.78, 0.76};
  c.cam.az = 0.56; c.cam.el = 0.27; c.cam.dist = 4.08; c.cam.fov = 32;
  c.cam.target = Vec3{0.5 * Lx, 0.42, 0.58 * Lz};
  return c;
}

FootbridgePrimitives buildFootbridgePrimitives(const FootbridgeConfig& cfg, uint32_t ny) {
  FootbridgePrimitives out;
  if (cfg.clearBox.enabled) {
    topopt::Primitive box;
    box.kind = topopt::Primitive::Kind::Box;
    box.role = topopt::Primitive::Role::Void;
    box.a = cfg.clearBox.lo();
    box.b = cfg.clearBox.hi();
    out.prims.push_back(box);
  }
  out.samples = topopt::sampleSpline(cfg.points, cfg.segments);
  // Near the travel limits Catmull-Rom can overshoot the domain, or turn
  // back in X even when the handles are ordered. Use one centreline for
  // the solved surface, its load and the arrows.
  for (size_t i = 0; i < out.samples.size(); ++i) {
    Vec3& p = out.samples[i];
    if (i > 0) p[0] = std::max(p[0], out.samples[i - 1][0]);
    p[1] = std::clamp(p[1], 0.0, 1.0);
  }
  topopt::RibbonOptions ro;
  ro.width = cfg.deckWidth;
  // A one-cell ribbon can split at each change of elevation. Keep the same physical
  // slab on both grids (four fine and two coarse cells at 512 x 256 x 256).
  ro.thickness = cfg.deckThickCells > 0 ? double(cfg.deckThickCells) / ny : std::max(1.0 / ny, 1.0 / 64);
  ro.headroom = cfg.headroom;
  ro.headroomWidthFrac = cfg.headroomWidthFrac;
  for (auto p : topopt::ribbonPrimitives(out.samples, ro)) {
    p.flags |= topopt::Primitive::kSpan;
    out.prims.push_back(p);
  }
  // One arrow per span stays between the handles even as the deck bends.
  // This only changes the markers. The force is distributed over the surface.
  const size_t spans = cfg.points.empty() ? 0 : cfg.points.size() - 1;
  for (size_t i = 0; i < spans; ++i) {
    const size_t k = (2 * i + 1) * (out.samples.size() - 1) / (2 * spans);
    const auto& p = out.samples[k];
    out.arrows.push_back({{p[0], p[1] + 0.018, p[2]}, {p[0], p[1] + 0.126, p[2]}});
  }
  return out;
}

}  // namespace app
