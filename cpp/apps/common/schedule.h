// Frame pacing shared by the native window, web page and recorder.
#pragma once

#include "common/timing.h"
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

// Never wait for a timing sample in a live viewer. Skip the measurement if
// all four staging buffers are still in flight. The solver keeps running.
class FrameTimer {
  // emdawnwebgpu passes an unset timestamp index to the browser as
  // 4294967295. Write both ends of each marker pass and read the outer pair.
  static constexpr uint32_t bytes = 4 * sizeof(int64_t);

 public:
  struct Sample {
    wgpu::Buffer buffer;
    uint32_t updates = 0;

    void map(uint32_t k) {
      updates = k;
      buffer.MapAsync(wgpu::MapMode::Read, 0, bytes, wgpu::CallbackMode::AllowSpontaneous,
                      [](wgpu::MapAsyncStatus, wgpu::StringView) {});
    }
  };

  explicit FrameTimer(const wgpu::Device& device) : timer_(device, 4) {
    wgpu::BufferDescriptor bd;
    bd.size = bytes;
    bd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
    for (auto& s : samples_) s.buffer = device.CreateBuffer(&bd);
  }

  void collect(UpdateScheduler& sched, std::vector<double>* log = nullptr) {
    for (auto& s : samples_) {
      if (s.buffer.GetMapState() != wgpu::BufferMapState::Mapped) continue;
      const auto* p = static_cast<const int64_t*>(s.buffer.GetConstMappedRange(0, bytes));
      const double ms = p ? double(p[3] - p[0]) / 1e6 : 0;
      s.buffer.Unmap();
      sched.measured(ms, s.updates);
      if (log) log->push_back(ms);
    }
  }

  Sample* begin(const wgpu::CommandEncoder& enc) {
    for (auto& s : samples_) {
      if (s.buffer.GetMapState() != wgpu::BufferMapState::Unmapped) continue;
      wgpu::ComputePassDescriptor d;
      d.timestampWrites = timer_.pass(0);
      enc.BeginComputePass(&d).End();
      return &s;
    }
    return nullptr;
  }

  void end(const wgpu::CommandEncoder& enc, Sample& s) const {
    wgpu::ComputePassDescriptor d;
    d.timestampWrites = timer_.pass(1);
    enc.BeginComputePass(&d).End();
    enc.CopyBufferToBuffer(timer_.resolve(enc, 4), 0, s.buffer, 0, bytes);
  }

 private:
  GpuTimer timer_;
  Sample samples_[4];
};

inline void encodeUpdates(topopt::Solver& solver, const wgpu::CommandEncoder& enc, uint32_t k) {
  if (!k) solver.encodeControls(enc);
  for (uint32_t i = 0; i < k; ++i) solver.encodeStep(enc);
  solver.encodeShow(enc);
}

}  // namespace app
