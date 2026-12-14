// GPU timestamp queries shared by the native tools and both viewers.
#pragma once

#include <webgpu/webgpu_cpp.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace app {

class GpuTimer {
 public:
  explicit GpuTimer(const wgpu::Device& device, uint32_t capacity = 2) : pairs_(capacity / 2) {
    if (!device.HasFeature(wgpu::FeatureName::TimestampQuery)) throw std::runtime_error("this device has no timestamp queries");
    wgpu::QuerySetDescriptor qd;
    qd.type = wgpu::QueryType::Timestamp;
    qd.count = capacity;
    queries_ = device.CreateQuerySet(&qd);
    wgpu::BufferDescriptor bd;
    bd.size = sizeof(int64_t) * capacity;
    bd.usage = wgpu::BufferUsage::QueryResolve | wgpu::BufferUsage::CopySrc;
    buffer_ = device.CreateBuffer(&bd);
    for (uint32_t i = 0; i < pairs_.size(); ++i) {
      pairs_[i].querySet = queries_;
      pairs_[i].beginningOfPassWriteIndex = 2 * i;
      pairs_[i].endOfPassWriteIndex = 2 * i + 1;
    }
  }

  // One timestamp at a boundary, or a pair attached to an individual pass.
  void stamp(const wgpu::CommandEncoder& enc, uint32_t index) const {
    wgpu::PassTimestampWrites tw;
    tw.querySet = queries_;
    if (index == 0) tw.beginningOfPassWriteIndex = index;
    else tw.endOfPassWriteIndex = index;
    wgpu::ComputePassDescriptor d;
    d.timestampWrites = &tw;
    enc.BeginComputePass(&d).End();
  }

  const wgpu::PassTimestampWrites* pass(size_t i) const { return &pairs_.at(i); }

  const wgpu::Buffer& resolve(const wgpu::CommandEncoder& enc, uint32_t count = 2) const {
    enc.ResolveQuerySet(queries_, 0, count, buffer_, 0);
    return buffer_;
  }

 private:
  wgpu::QuerySet queries_;
  wgpu::Buffer buffer_;
  std::vector<wgpu::PassTimestampWrites> pairs_;
};

}  // namespace app
