// Anti-aliased 2D overlay drawn on the CPU into an RGBA8 frame: the deck's
// spline with its control handles, the clearance-box handle and a cursor sprite. Used by the recorder (the
// interactive frontends draw their handles themselves).
#pragma once

#include "common/footbridge.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace app {

// The interactive frontends draw and pick the same shapes in screen pixels.
// A square is its center and two half diagonals. vis == 0 hides an edge-on target.
struct DragGizmo {
  struct Axis { double ux, uy, vis, tipX, tipY; };
  struct Plane { double x, y, dx, dy, ex, ey, vis; };
  double cx, cy, depth, size;
  Axis axes[3];
  Plane planes[3];
};
struct DragHandle { int id; Vec3 p; double x, y, z; };
struct DragHit { int handle = -1, axis = -1; Vec3 p{}; };
std::vector<DragHandle> bridgeHandles(const topopt::Projection& B, const FootbridgeConfig& bridge);
DragGizmo dragGizmo(const topopt::Projection& B, const Vec3& p, const Vec3& origin, bool bridge, double ui = 1);
DragHit pickDrag(const topopt::Projection& B, const Vec3& load, const FootbridgeConfig* bridge, int selected,
                 double x, double y, double ui = 1, bool touch = false);
// Pointer displacement from the grab in pixels. Modes 0..2 move along an axis,
// 3 in the view plane, and 4..6 in the plane perpendicular to axis (mode - 4).
Vec3 dragPosition(const topopt::Projection& B, Vec3 start, int axis, double dx, double dy);

struct OverlayCursor { double x = 0, y = 0; bool grabbing = false; double alpha = 1, scale = 1.15; };
struct FootbridgeOverlay {
  std::vector<Vec3> samples;  // deck centerline
  std::vector<Vec3> points;   // control points
  std::optional<ClearBox> clearBox;
  int activeHandle = -1, hoverHandle = -1;
  bool activeBox = false, hoverBox = false;
  std::optional<OverlayCursor> cursor;
  double uiAlpha = 1, scale = 1;
};
void drawFootbridgeOverlay(uint8_t* rgba, int W, int H, const topopt::Camera& cam, const FootbridgeOverlay& o, double Lx = 2, double Lz = 1);

}  // namespace app
