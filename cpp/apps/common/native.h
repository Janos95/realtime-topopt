// Host helpers for the native frontends and tools: a WebGPU device on the fastest adapter, blocking waits and
// readbacks, GPU timestamps. Written against webgpu_cpp.h; the blocking parts need a native implementation (Dawn).
#pragma once

#include "common/timing.h"

#include "topopt/topopt.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace app {

struct GpuOptions {
  wgpu::Instance instance = nullptr;          // use this instance (windowed apps create the surface from it first)
  wgpu::Surface compatibleSurface = nullptr;  // for windowed apps
  bool verbose = false;
  bool quantizedTimestamps = false;  // keep Dawn's 0.1 ms rounding of timestamp queries
};

struct Gpu {
  wgpu::Instance instance;
  wgpu::Adapter adapter;
  wgpu::Device device;
  std::string adapterName, driver;
  bool timestamps = false;  // timestamp-query is enabled on the device

  void submit(const wgpu::CommandEncoder& encoder) const;
  // For offline measurements. Submit and wait for the requested timestamps.
  struct Times {
    std::vector<int64_t> ns;
    double ms(size_t first = 0, size_t last = 1) const { return double(ns[last] - ns[first]) / 1e6; }
  };
  Times submitTimed(const wgpu::CommandEncoder& encoder, const GpuTimer& timer, uint32_t count = 2) const;
  // blocks until everything submitted so far has finished on the GPU
  void waitIdle() const;
  // CopySrc buffer, byte offset, number of T elements. Blocks until mapped.
  template <class T = uint8_t>
  std::vector<T> read(const wgpu::Buffer& buffer, uint64_t offset, uint64_t count) const {
    std::vector<T> out(count);
    readInto(buffer, offset, count * sizeof(T), out.data());
    return out;
  }
  // blocking readback of mip level 0 of a 2D RGBA8/BGRA8 texture (needs CopySrc usage) as tightly packed rows
  std::vector<uint8_t> readTexture(const wgpu::Texture& texture, uint32_t width, uint32_t height) const;

 private:
  void readInto(const wgpu::Buffer& buffer, uint64_t offset, uint64_t size, void* out) const;
};

// an instance that supports blocking waits (WaitAny with a timeout)
wgpu::Instance createInstance();

// Instance + high-performance adapter + device with the large buffer limits the 3D grids need and, when available,
// timestamp-query and float32-filterable (the same requests as the web page makes). Throws std::runtime_error.
Gpu createGpu(const GpuOptions& options = {});

// blocks until solver.init() has finished
void runUntilReady(const Gpu& gpu, topopt::Solver& solver);
// blocking Solver::requestStats
topopt::Stats readStats(const Gpu& gpu, topopt::Solver& solver);

// 8-bit RGBA PNG (stored, no compression library needed)
void writePng(const std::string& path, uint32_t width, uint32_t height, const uint8_t* rgba);

// FNV-1a, 64 bit: fingerprints of fields and frames for the regression checks (cpp/tests)
uint64_t fnv1a(const void* data, size_t size);

std::vector<uint8_t> readFile(const std::string& path);
void writeFile(const std::string& path, const void* data, size_t size);

}  // namespace app
