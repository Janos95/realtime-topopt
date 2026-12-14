// The same two spline drags and clearance-box slide drive the recorder
// and the solver trace. Evaluate from the start pose so frames can be skipped.
#pragma once

#include "footbridge.h"

namespace app {

inline bool footbridgeMotion(const FootbridgeConfig& start, int frame, FootbridgeConfig& pose) {
  pose = start;
  bool dragging = false;
  auto slide = [&](int first, double& z, double target) {
    if (frame < first) return;
    if (frame > first + 54) {
      z = target;
      return;
    }
    const double t = (frame - first) / 54.0;
    z += (target - z) * (t * t * (3 - 2 * t));
    dragging = true;
  };
  slide(230, pose.points[1][2], 0.28);
  slide(360, pose.points[3][2], 0.72);
  slide(530, pose.clearBox.cz, 0.50);
  return dragging;
}

}  // namespace app
