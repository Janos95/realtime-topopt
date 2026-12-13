// The footbridge example scene: a deck that follows a spline through draggable control points, carrying a
// distributed load, on four small footings, with a movable clearance box that the structure has to avoid.
// Sample the arrows from the same centerline as the physical load.
#pragma once

#include "topopt/topopt.h"

#include <vector>

namespace app {

using topopt::Vec3;

struct ClearBox {
  bool enabled = true;
  double cx = 0, cy = 0, cz = 0, sx = 0, sy = 0, sz = 0;  // centre and size, domain units
  Vec3 lo() const { return {cx - sx / 2, cy - sy / 2, cz - sz / 2}; }
  Vec3 hi() const { return {cx + sx / 2, cy + sy / 2, cz + sz / 2}; }
};

struct FootbridgeConfig {
  std::vector<topopt::Support> supports;
  std::vector<Vec3> points;  // spline control points (the two ends are fixed, the inner ones are handles)
  double deckWidth = 0.46;
  int deckThickCells = 0;  // 0: 1/64 of the domain height, at least one cell
  double headroom = 0.18, headroomWidthFrac = 1.15;
  int segments = 32;
  double totalF = 1.0;
  ClearBox clearBox;
  double volPenalty = 36, gamma = 0.14;
  topopt::Camera cam;
};
// Domain Lx x 1 x Lz (2 x 1 x 1 for the 2n x n x n grids).
FootbridgeConfig defaultFootbridgeConfig(double Lx = 2, double Lz = 1);

struct FootbridgePrimitives {
  std::vector<topopt::Primitive> prims;  // the clearance box (void) first, then the deck segments (solid, loaded)
  std::vector<Vec3> samples;             // the deck's centerline
  std::vector<topopt::LoadArrow> arrows; // force markers between control points
};
// ny: grid height in cells (the deck thickness is measured down from the load surface).
FootbridgePrimitives buildFootbridgePrimitives(const FootbridgeConfig& cfg, uint32_t ny);

}  // namespace app
