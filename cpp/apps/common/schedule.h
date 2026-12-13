// Frame pacing shared by the native window, web page and recorder.
#pragma once

#include "topopt/topopt.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace app {

inline constexpr double kFrameBudgetMs = 11;

struct UpdateScheduler {
  static constexpr double maxBatch = 3;
  double budget, kf, acc = 0;
  bool manual;
  double cEst = -1, rEst = -1;  // diagnostic ms per update (including display) and per render-only frame

  // The first two iterates fill the volume with translucent material.
  // One small batch costs less than ray marching both of them.
  UpdateScheduler(double ms = kFrameBudgetMs, double k = -1)
      : budget(ms > 0 ? ms : kFrameBudgetMs), kf(k > 0 ? k : maxBatch), manual(k > 0) {}

  void restart() { *this = {budget, manual ? kf : -1}; }

  // Use the throughput of the whole frame, including transfers and
  // rendering. Limit how much a single late timestamp can change the rate.
  void measured(double ms, uint32_t k) {
    if (!(ms > 0)) return;
    if (!k) { rEst = ms; return; }
    cEst = cEst < 0 ? ms / k : 0.8 * cEst + 0.2 * ms / k;
    if (manual) return;
    const double goal = std::clamp(budget * k / ms, 1., maxBatch);
    kf += 0.2 * (goal - kf);
  }

  uint32_t beginFrame(bool running = true, bool edited = false) {
    if (!running) return 0;
    // Keep a single update while a handle is held, even between mouse
    // events. Extra steps at a transient load can erase a support.
    if (edited && !manual) return 1;
    acc += kf;
    const auto count = uint32_t(std::floor(acc));
    acc -= count;
    return count;
  }
};

inline void encodeUpdates(topopt::Solver& solver, const wgpu::CommandEncoder& enc, uint32_t k) {
  if (!k) solver.encodeControls(enc);
  for (uint32_t i = 0; i < k; ++i) solver.encodeStep(enc);
  solver.encodeShow(enc);
}

}  // namespace app
