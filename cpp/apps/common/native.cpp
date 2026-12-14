#include "common/native.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace app {

namespace {
std::string str(wgpu::StringView s) { return s.data ? std::string(s.data, s.length == WGPU_STRLEN ? std::strlen(s.data) : s.length) : std::string(); }
}  // namespace

wgpu::Instance createInstance() {
  static const wgpu::InstanceFeatureName kInstanceFeatures[] = {wgpu::InstanceFeatureName::TimedWaitAny};
  wgpu::InstanceDescriptor id;
  id.requiredFeatureCount = 1;
  id.requiredFeatures = kInstanceFeatures;
  wgpu::Instance instance = wgpu::CreateInstance(&id);
  if (!instance) throw std::runtime_error("WebGPU: cannot create an instance");
  return instance;
}

Gpu createGpu(const GpuOptions& options) {
  Gpu g;
  g.instance = options.instance ? options.instance : createInstance();

  wgpu::RequestAdapterOptions ao;
  ao.powerPreference = wgpu::PowerPreference::HighPerformance;
  ao.compatibleSurface = options.compatibleSurface;
  std::string err;
  g.instance.WaitAny(g.instance.RequestAdapter(&ao, wgpu::CallbackMode::WaitAnyOnly,
                                               [&](wgpu::RequestAdapterStatus s, wgpu::Adapter a, wgpu::StringView m) {
                                                 if (s == wgpu::RequestAdapterStatus::Success) g.adapter = std::move(a);
                                                 else err = str(m);
                                               }),
                     UINT64_MAX);
  if (!g.adapter) throw std::runtime_error("WebGPU: no adapter: " + err);
  wgpu::AdapterInfo info;
  g.adapter.GetInfo(&info);
  g.adapterName = str(info.device);
  g.driver = str(info.description);

  std::vector<wgpu::FeatureName> features;
  for (wgpu::FeatureName f : {wgpu::FeatureName::Float32Filterable, wgpu::FeatureName::TimestampQuery})
    if (g.adapter.HasFeature(f)) features.push_back(f);
  g.timestamps = g.adapter.HasFeature(wgpu::FeatureName::TimestampQuery);
  wgpu::Limits adapterLimits;
  g.adapter.GetLimits(&adapterLimits);
  wgpu::Limits limits;
  limits.maxStorageBufferBindingSize = adapterLimits.maxStorageBufferBindingSize;
  limits.maxBufferSize = adapterLimits.maxBufferSize;

  wgpu::DeviceDescriptor dd;
  dd.label = "topopt";
  // Dawn rounds timestamp queries to 0.1 ms unless this toggle is off; the tools want the raw values
  static const char* const kOff[] = {"timestamp_quantization"};
  wgpu::DawnTogglesDescriptor toggles;
  toggles.disabledToggleCount = 1;
  toggles.disabledToggles = kOff;
  if (!options.quantizedTimestamps) dd.nextInChain = &toggles;
  dd.requiredFeatureCount = features.size();
  dd.requiredFeatures = features.data();
  dd.requiredLimits = &limits;
  dd.SetUncapturedErrorCallback([](const wgpu::Device&, wgpu::ErrorType type, wgpu::StringView message) {
    std::fprintf(stderr, "WebGPU error (%d): %s\n", int(type), str(message).c_str());
  });
  dd.SetDeviceLostCallback(wgpu::CallbackMode::AllowSpontaneous,
                           [](const wgpu::Device&, wgpu::DeviceLostReason reason, wgpu::StringView message) {
                             if (reason != wgpu::DeviceLostReason::Destroyed && reason != wgpu::DeviceLostReason::CallbackCancelled)
                               std::fprintf(stderr, "WebGPU device lost (%d): %s\n", int(reason), str(message).c_str());
                           });
  g.instance.WaitAny(g.adapter.RequestDevice(&dd, wgpu::CallbackMode::WaitAnyOnly,
                                             [&](wgpu::RequestDeviceStatus s, wgpu::Device d, wgpu::StringView m) {
                                               if (s == wgpu::RequestDeviceStatus::Success) g.device = std::move(d);
                                               else err = str(m);
                                             }),
                     UINT64_MAX);
  if (!g.device) throw std::runtime_error("WebGPU: no device: " + err);
  if (options.verbose) std::fprintf(stderr, "GPU: %s (%s)\n", g.adapterName.c_str(), g.driver.c_str());
  return g;
}

void Gpu::submit(const wgpu::CommandEncoder& encoder) const {
  auto cb = encoder.Finish();
  device.GetQueue().Submit(1, &cb);
}

void Gpu::waitIdle() const {
  instance.WaitAny(device.GetQueue().OnSubmittedWorkDone(wgpu::CallbackMode::WaitAnyOnly, [](wgpu::QueueWorkDoneStatus, wgpu::StringView) {}),
                   UINT64_MAX);
}

static const uint8_t* mapRead(const wgpu::Instance& instance, const wgpu::Buffer& buffer) {
  auto mapped = buffer.MapAsync(wgpu::MapMode::Read, 0, buffer.GetSize(), wgpu::CallbackMode::WaitAnyOnly,
                                [](wgpu::MapAsyncStatus, wgpu::StringView) {});
  if (instance.WaitAny(mapped, UINT64_MAX) != wgpu::WaitStatus::Success || buffer.GetMapState() != wgpu::BufferMapState::Mapped)
    throw std::runtime_error("WebGPU: buffer readback failed");
  return static_cast<const uint8_t*>(buffer.GetConstMappedRange());
}

void Gpu::readInto(const wgpu::Buffer& buffer, uint64_t offset, uint64_t size, void* out) const {
  const uint64_t padded = (size + 3) & ~uint64_t(3);
  wgpu::BufferDescriptor bd;
  bd.size = padded;
  bd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
  wgpu::Buffer rb = device.CreateBuffer(&bd);
  wgpu::CommandEncoder enc = device.CreateCommandEncoder();
  enc.CopyBufferToBuffer(buffer, offset, rb, 0, padded);
  submit(enc);
  std::memcpy(out, mapRead(instance, rb), size);
  rb.Unmap();
}

std::vector<uint8_t> Gpu::readTexture(const wgpu::Texture& texture, uint32_t width, uint32_t height) const {
  const uint32_t rowBytes = (width * 4 + 255) & ~255u;
  wgpu::BufferDescriptor bd;
  bd.size = uint64_t(rowBytes) * height;
  bd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
  wgpu::Buffer tmp = device.CreateBuffer(&bd);
  wgpu::CommandEncoder enc = device.CreateCommandEncoder();
  wgpu::TexelCopyTextureInfo src;
  src.texture = texture;
  wgpu::TexelCopyBufferInfo dst;
  dst.buffer = tmp;
  dst.layout.bytesPerRow = rowBytes;
  dst.layout.rowsPerImage = height;
  wgpu::Extent3D ext{width, height, 1};
  enc.CopyTextureToBuffer(&src, &dst, &ext);
  submit(enc);
  const auto* padded = mapRead(instance, tmp);
  std::vector<uint8_t> out(size_t(width) * height * 4);
  for (uint32_t y = 0; y < height; y++) std::memcpy(&out[size_t(y) * width * 4], &padded[size_t(y) * rowBytes], size_t(width) * 4);
  tmp.Unmap();
  return out;
}

Gpu::Times Gpu::submitTimed(const wgpu::CommandEncoder& enc, const GpuTimer& timer, uint32_t count) const {
  const auto& buffer = timer.resolve(enc, count);
  submit(enc);
  return {read<int64_t>(buffer, 0, count)};
}

void runUntilReady(const Gpu& gpu, topopt::Solver& solver) {
  while (!solver.ready()) {
    gpu.waitIdle();
    gpu.instance.ProcessEvents();
    solver.update();
  }
}

topopt::Stats readStats(const Gpu& gpu, topopt::Solver& solver) {
  const uint64_t serial = solver.statsSerial();
  solver.requestStats();
  while (solver.statsSerial() == serial) {
    gpu.waitIdle();
    gpu.instance.ProcessEvents();
    solver.update();
  }
  return solver.stats();
}

uint64_t fnv1a(const void* data, size_t size) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < size; i++) { h ^= p[i]; h *= 1099511628211ull; }
  return h;
}

std::vector<uint8_t> readFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

void writeFile(const std::string& path, const void* data, size_t size) {
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot write " + path);
  f.write(static_cast<const char*>(data), std::streamsize(size));
}

}  // namespace app
