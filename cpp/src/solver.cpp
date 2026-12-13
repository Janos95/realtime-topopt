// Coupled geometric multigrid. The active design level can change between
// updates. Each level keeps its state and its design. Corrections are
// expressed relative to a restriction, so revisiting a level preserves detail.
//
// The elasticity cycle restricts the residual of the current displacement
// and uses Chebyshev block Jacobi all the way to the smallest grid.
// The ascending sweep estimates the energy of its correction. The design
// cycle restricts a weighted complementary-energy gradient and smooths the
// prolongated correction with a local Newton step.
#include "topopt/solver.h"

#include "gpu_util.h"
#include "jsnum.h"
#include "wgsl.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <unordered_map>

namespace topopt {

namespace {

using jsnum::pow2Floor;
using jsnum::toPrecision;

// Shared with the solver kernels and diagnostic tools.
constexpr uint32_t SL_RZ = 0, SL_FF = 127, SL_STATS = 128, SL_LOAD = 162;
constexpr uint32_t SL_INERTIA = 164, SL_MOTION = 166, SL_SCALE = 167, SL_NSLOTS = 4096;
constexpr int CHEB_DEGC = 2;
const double SIGMA = 1.4142135623730951 / 6;  // Modica-Mortola surface tension of the double well

struct Word {
  enum Type { U, F } type;
  double value;
};
Word U(double v) { return {Word::U, v}; }
Word F(double v) { return {Word::F, v}; }
using Words = std::vector<Word>;
using Binds = std::vector<std::pair<uint32_t, gpu::Res>>;

struct Op {
  wgpu::ComputePipeline pipeline;
  wgpu::BindGroup bindGroup;
  uint32_t wx = 1, wy = 1, wz = 1;
  std::string name;    // kernel variant and level (for profiling)
  uint64_t bytes = 0;  // total size of the buffers it binds
};
using Ops = std::vector<Op>;
// A phase only borrows its program for the duration of encode/submit.
struct Phase { const char* name; const Ops& ops; };

struct Level {
  uint32_t l = 0, nex = 0, ney = 0, nez = 0, nnx = 0, nny = 0, nnz = 0;
  uint64_t nn = 0, neP = 0;  // nodes and pairs of elements in z
  uint32_t stride = 0;  // x-stride of the padded nodal planes (multiple of 16)
  uint64_t nPlane = 0, nVec = 0;
  uint32_t maskStride = 0;
  uint64_t maskWords = 0;
  uint32_t bz = 4, bzC = 4;  // z-depth of the kernels' tiles on this level / of the restriction to the next
  double eScale = 1;
  wgpu::Buffer MASK, E, b, xA, xB;
};

struct Box {
  uint32_t x0, x1, y0, y1, z0, z1;
  float bottom, top;  // coverage of the first and last layers of a surface pad
};

uint32_t ceilDiv(uint64_t a, uint64_t b) { return uint32_t((a + b - 1) / b); }

// The largest eigenvalue of the unit cube with a 3x3 block Jacobi
// preconditioner is attained by dilation or trace-free extension.
// Bounding each cell bounds their assembly by the Rayleigh quotient.
double blockRadius(double nu) {
  return std::max(18 * (1 + nu) / (11 - 12 * nu), 36 * (1 - 2 * nu) / (13 - 24 * nu));
}

// The initial solve and live statistics use the same prefix of the
// scalar buffer. A restart can discard a pending map. Its callback
// holds no references into the solver.
struct Readback {
  static constexpr uint64_t bytes = (SL_STATS + 7) * sizeof(float);
  wgpu::Buffer rb;
  std::shared_ptr<std::atomic<int>> result;

  void request(const wgpu::Device& device, const wgpu::Buffer& src) {
    if (!rb) rb = gpu::buffer(device, bytes, wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst, "topopt.readback");
    auto enc = device.CreateCommandEncoder();
    enc.CopyBufferToBuffer(src, 0, rb, 0, bytes);
    auto cb = enc.Finish();
    device.GetQueue().Submit(1, &cb);
    result = std::make_shared<std::atomic<int>>(0);
    rb.MapAsync(wgpu::MapMode::Read, 0, bytes, wgpu::CallbackMode::AllowSpontaneous,
                [done = result](wgpu::MapAsyncStatus status, wgpu::StringView) { *done = status == wgpu::MapAsyncStatus::Success ? 1 : -1; });
  }

  bool take(std::vector<float>& out) {
    if (!result || !result->load()) return false;
    if (result->load() < 0) throw std::runtime_error("topopt::Solver: scalar readback failed");
    result.reset();
    const auto* p = static_cast<const float*>(rb.GetConstMappedRange(0, bytes));
    if (!p) throw std::runtime_error("topopt::Solver: missing map");
    out.assign(p, p + bytes / sizeof(float));
    rb.Unmap();
    return true;
  }
};

using Flags = std::vector<std::pair<const char*, std::string>>;
const char* b01(bool v) { return v ? "1" : "0"; }

}  // namespace

struct Kernels {
  std::unordered_map<std::string, wgpu::ComputePipeline> pipes;
  std::vector<Solver::ShaderText> sources;
  std::vector<Solver::KernelSpan>* trace = nullptr;
  std::function<const wgpu::PassTimestampWrites*(size_t)> timestamp;
};

// Each nonlinear level sees a suffix of the same elastic hierarchy.
// State and geometry live on their own level. Only one level relaxes at
// a time, so all levels share the residual, element energies and scratch buffers.
struct Field {
  Kernels& kernels;
  explicit Field(Kernels& k) : kernels(k) {}

  wgpu::Device device;
  wgpu::Queue queue;
  Grid g;
  SolverParams o;
  uint64_t N = 0;
  std::span<Level> levels;
  double aeScale = 1, radius = 1;

  uint64_t allocated = 0;
  // V is the local displacement. In sparse mode the smooth component
  // lives in low and is prolonged on demand, even in untouched regions.
  wgpu::Buffer V, low, phi, phiR, phiBase, E, S;
  wgpu::Buffer r, AE, dX, part;  // shared between levels
  wgpu::TextureView correction;
  wgpu::Sampler interp;
  wgpu::Buffer loadU, padU, padSave, regUInit, downPadU;
  uint64_t padSaveCap = 0;
  bool buffered = false;

  // scene, load, pad
  Load load;
  // The same bounds delimit the load texture for a ribbon.
  struct Patch {
    float x0, y0, z0, fy, x1, y1, z1, pad = 0;
    bool operator==(const Patch&) const = default;
  };
  bool patchCurrent = false;
  std::optional<Patch> patch;
  std::optional<Box> padBox, padPrev;
  bool controlsPending = false;
  int appliedMask = 0;  // mask on the stored field, until we apply the next edit

  // prescribed regions and the distributed ribbon load
  bool useRegions = false, useRibbonLoad = false;
  wgpu::Buffer regMask, phiSave, regU;  // fixed cells, hidden design and primitives
  wgpu::TextureView loadTexView;  // height per node column, -1 for no load
  std::vector<Primitive> lastPrims;
  double lastTotalF = 1;

  wgpu::TextureView tNode, tElem, tCoarse, tDesign;
  wgpu::TextureView occupiedBricks, activeBricks;

  // pipelines, ops, programs
  std::unordered_map<std::string, wgpu::ComputePipeline> variants;  // by level and flags for the current parameters
  std::unordered_map<std::string, Op> ops;
  struct Program { Ops state, design, activity; };
  std::optional<Program> passes;

  // run state
  double Cref = 0;
  bool initialized = false;

  // ---------------------------------------------------------------- infrastructure
  wgpu::Buffer buf(uint64_t bytes, wgpu::BufferUsage extra = wgpu::BufferUsage::None, const char* label = "topopt.solver") {
    const uint64_t size = std::max<uint64_t>(16, (bytes + 15) / 16 * 16);
    allocated += size;
    return gpu::buffer(device, size, wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::CopyDst | extra, label);
  }
  wgpu::Buffer uniform(uint64_t bytes) { return gpu::buffer(device, bytes, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "topopt.solver.uniform"); }
  void writeFloats(const wgpu::Buffer& b, uint64_t slot, std::initializer_list<float> v) { queue.WriteBuffer(b, slot * 4, v.begin(), v.size() * 4); }

  bool useLoadPad() const { return o.loadPad > 0; }
  double gScale() const {
    const double nun = o.volPenalty / double(N);
    const double gamn = o.gamma / (SIGMA * g.ny * g.ny);
    return pow2Floor(16.0 / std::max({2.0 * nun, gamn, 1e-20}));
  }
  double dScale() const { return pow2Floor(256.0 / std::max(o.sdsTau, 1e-6)); }

  // numeric template parameters of a kernel that runs on level l (see cpp/shaders/solver/*.wgsl)
  wgsl::Defines defines(uint32_t l) const {
    wgsl::Defines d;
    d.set("PACK_WORK", b01(o.f16Krylov));
    auto level = [&](const Level& lv, const std::string& sfx) {
      d.set("BZ" + sfx + "_U", std::to_string(lv.bz) + "u").set("BZ" + sfx, std::to_string(lv.bz));
      d.set("BZC" + sfx + "_U", std::to_string(lv.bzC) + "u").set("BZC" + sfx, std::to_string(lv.bzC));
      const double scale = double(1u << levels.front().l);
      d.set("E_INV_SCALE" + sfx, toPrecision(1 / (lv.eScale * scale))).set("E_SCALE" + sfx, toPrecision(lv.eScale * scale));
    };
    level(levels[l], "");
    if (l + 1 < levels.size()) level(levels[l + 1], "_COARSE");
    if (l > 0) level(levels[l - 1], "_FINE");
    const uint32_t bzd = std::min(levels[0].bz, 16u);
    d.set("BZ_DESIGN_U", std::to_string(bzd) + "u").set("BZ_DESIGN", std::to_string(bzd));
    d.set("AE_SCALE", toPrecision(aeScale)).set("AE_INV_SCALE", toPrecision(1 / aeScale));
    d.set("G_SCALE", toPrecision(gScale())).set("G_INV_SCALE", toPrecision(1 / gScale()));
    d.set("D_SCALE", toPrecision(dScale())).set("D_INV_SCALE", toPrecision(1 / dScale()));
    // elasticity constants of the modal element matrix
    const double nu = o.nu, lam = nu / ((1 + nu) * (1 - 2 * nu)), mu = 1 / (2 * (1 + nu));
    d.set("K_LAM16", toPrecision(lam / 16)).set("K_2MU16", toPrecision((2 * mu) / 16)).set("K_MU16", toPrecision(mu / 16));
    d.set("K_B1", toPrecision((lam + 3 * mu) / 48)).set("K_B2", toPrecision(lam / 48)).set("K_S2", toPrecision(mu / 48));
    d.set("K_XYZ", toPrecision((lam + 4 * mu) / 144)).set("D0_BLK", toPrecision((lam + 4 * mu) / 9)).set("C0_BLK", toPrecision((lam + mu) / 12));
    return d;
  }

  wgpu::ComputePipeline pipe(const std::string& family, uint32_t level, Flags flags = {}) {
    std::sort(flags.begin(), flags.end(), [](const auto& a, const auto& b) { return std::strcmp(a.first, b.first) < 0; });
    std::string variant = family;
    for (const auto& [k, v] : flags) variant += std::string(" ") + k + "=" + v;
    // Controls change every frame during a drag. Don't expand WGSL to look up an existing pipeline.
    const std::string key = variant + '@' + std::to_string(level);
    if (auto it = variants.find(key); it != variants.end()) return it->second;
    wgsl::Defines d = defines(level);
    for (const auto& [k, v] : flags) d.set(k, v);
    const std::string code = wgsl::source("solver/" + family + ".wgsl", d);
    auto& p = kernels.pipes[code];
    if (!p) {
      p = gpu::computePipeline(device, code, family.c_str());
      kernels.sources.push_back({variant, code});
    }
    return variants.emplace(key, p).first->second;
  }

  static uintptr_t idOf(const gpu::Res& r) {
    return reinterpret_cast<uintptr_t>(r.e.buffer ? static_cast<void*>(r.e.buffer.Get()) : static_cast<void*>(r.e.textureView.Get()));
  }
  // An op: a kernel with a uniform block at binding 0, resources at the given bindings and a dispatch size.
  // The uniform block is either built from `words` (owned by the op) or a buffer of the solver (`ownUniform`).
  Op opOf(const wgpu::ComputePipeline& pipeline, const Words& words, const wgpu::Buffer& ownUniform, const Binds& binds, uint32_t gx, uint32_t gy,
          uint32_t gz, const Binds& extra = {}) {
    std::string key = std::to_string(reinterpret_cast<uintptr_t>(pipeline.Get())) + '|';
    for (const auto& [k, b] : binds) key += std::to_string(k) + ':' + std::to_string(idOf(b)) + ',';
    key += '|';
    for (const auto& [k, b] : extra) key += std::to_string(k) + ':' + std::to_string(idOf(b)) + ',';
    key += '|';
    std::vector<uint32_t> data((words.size() + 3) / 4 * 4, 0u);
    for (size_t i = 0; i < words.size(); i++) {
      const Word& w = words[i];
      if (w.type == Word::F) { const float fv = float(w.value); std::memcpy(&data[i], &fv, 4); }
      else data[i] = uint32_t(w.value);
      key += std::to_string(data[i]) + ',';
    }
    if (ownUniform) key += 'U' + std::to_string(reinterpret_cast<uintptr_t>(ownUniform.Get()));
    key += '|' + std::to_string(gx) + ',' + std::to_string(gy) + ',' + std::to_string(gz);
    auto it = ops.find(key);
    if (it != ops.end()) return it->second;
    wgpu::Buffer ub = ownUniform;
    if (!ub) {
      ub = uniform(data.size() * 4);
      queue.WriteBuffer(ub, 0, data.data(), data.size() * 4);
    }
    std::vector<std::pair<uint32_t, gpu::Res>> entries;
    entries.emplace_back(0, gpu::Res(ub));
    for (const auto& e : binds) entries.push_back(e);
    for (const auto& e : extra) entries.push_back(e);
    Op o2;
    o2.pipeline = pipeline;
    o2.bindGroup = gpu::bindGroupAt(device, pipeline, std::move(entries));
    o2.wx = gx; o2.wy = gy; o2.wz = gz;
    ops.emplace(std::move(key), o2);
    return o2;
  }
  Op op3D(const std::string& family, uint32_t level, const Flags& flags, const Words& words, const Binds& binds, uint32_t gx, uint32_t gy, uint32_t gz,
          const Binds& extra = {}) {
    Op op = opOf(pipe(family, level, flags), words, nullptr, binds, gx, gy, gz, extra);
    op.name = family;
    for (const auto& [k, v] : flags) op.name += std::string(" ") + k + "=" + v;
    op.name += " @L" + std::to_string(level);
    op.bytes = 0;
    for (const Binds* bs : {&binds, &extra}) for (const auto& [k, res] : *bs) if (res.e.buffer) op.bytes += res.e.buffer.GetSize();
    return op;
  }
  // op over `threads` invocations in 1D workgroups of 256, folded into two dispatch dimensions
  Op opThreads(const std::string& family, uint32_t level, const Flags& flags, const Words& words, const Binds& binds, uint64_t threads,
               const Binds& extra = {}) {
    const uint64_t nwg = std::max<uint64_t>(1, (threads + 255) / 256);
    const uint32_t wx = uint32_t(std::min<uint64_t>(nwg, 32768)), wy = ceilDiv(nwg, wx);
    return op3D(family, level, flags, words, binds, wx, wy, 1, extra);
  }

  void encode(const wgpu::CommandEncoder& enc, std::initializer_list<Phase> phases, const PassTimestamps& ts = nullptr) const {
    for (const Phase& ph : phases) {
      wgpu::ComputePassDescriptor d;
      d.label = ph.name;
      if (ts) d.timestampWrites = ts(ph.name);
      wgpu::ComputePassEncoder pass;
      for (const auto& op : ph.ops) {
        if (kernels.trace) {
          if (kernels.timestamp) d.timestampWrites = kernels.timestamp(kernels.trace->size());
          kernels.trace->push_back({ph.name, op.name, op.bytes});
        }
        if (!pass) pass = enc.BeginComputePass(&d);
        pass.SetPipeline(op.pipeline);
        pass.SetBindGroup(0, op.bindGroup);
        pass.DispatchWorkgroups(op.wx, op.wy, op.wz);
        if (kernels.trace) {
          pass.End();
          pass = nullptr;
        }
      }
      if (pass) pass.End();
    }
  }
  // ---------------------------------------------------------------- setup
  void workspace() {
    constexpr uint64_t Fb = sizeof(float);
    Level& lv0 = levels[0];
    const size_t L = levels.size() - 1;
    r = buf(lv0.nVec * Fb);
    E = buf(lv0.neP * Fb);
    radius = blockRadius(o.nu);
    for (size_t l = 0; l <= L; l++) {
      Level& lv = levels[l];
      lv.MASK = buf(lv.maskWords * 4);
      if (l == 0) {
        lv.E = E;
      } else {
        lv.E = buf(lv.neP * Fb);
        const uint64_t vWords = lv.nn * (o.f16Krylov ? 2 : 3);
        lv.b = buf(vWords * Fb);
        lv.xA = buf(vWords * Fb);
        lv.xB = buf(vWords * Fb);
      }
    }
    AE = buf(lv0.neP * Fb);
    dX = buf(lv0.neP * Fb / 2);

    // All reductions share one vec4 per workgroup.
    const uint64_t wgNode = uint64_t(ceilDiv(lv0.nnx, 15)) * ceilDiv(lv0.nny, 15) * ceilDiv(lv0.nnz, lv0.bz);
    const uint64_t wgElem = uint64_t(ceilDiv(lv0.nex, 16)) * ceilDiv(lv0.ney, 16) * ceilDiv(lv0.nez, lv0.bz);
    const uint64_t wgLoad = uint64_t(ceilDiv(lv0.nnx, 16)) * ceilDiv(lv0.nnz, 16);
    part = buf(std::max<uint64_t>({wgNode, wgElem, wgLoad, 256}) * 16);
  }
  void allocate(const Field* fine) {
    const Level& lv = levels.front();
    g = {lv.nex, lv.ney, lv.nez};
    N = g.cells();
    aeScale = pow2Floor(8.0 * std::sqrt(double(N)));
    E = lv.E;
    V = buf(lv.nVec * 4);
    phi = buf(N * 4);
    correction = volume(g.nx / 2, g.ny / 2, g.nz / 2, wgpu::TextureFormat::RGBA16Float);
    wgpu::SamplerDescriptor sd;
    sd.magFilter = sd.minFilter = wgpu::FilterMode::Linear;
    interp = device.CreateSampler(&sd);
    phiR = buf(N * 4);
    if (fine) {
      phiBase = buf(N * 4);
      r = fine->r;
      AE = fine->AE;
      dX = fine->dX;
      part = fine->part;
      radius = fine->radius;
    }
    loadU = uniform(sizeof(Patch));
    padU = uniform(sizeof(Box));
    downPadU = uniform(sizeof(Box));
    S = buf(SL_NSLOTS * 4, wgpu::BufferUsage::Uniform);
  }

  void setScene(std::span<const Support> supports) {
    for (auto& lv : levels) {
      std::vector<uint32_t> mask(lv.maskWords, 0x77777777u);
      // Eight nodes per word. The padding after the last node stays fixed.
      const uint32_t last = 0x77777777u >> (4 * (8 * lv.maskStride - lv.nnx));
      for (size_t i = lv.maskStride - 1; i < mask.size(); i += lv.maskStride) mask[i] = last;
      // Every coarse basis function that contributes to a prescribed fine
      // node must also be fixed there. Round the fine support outwards, so
      // interpolating a coarse correction respects the fine constraints.
      const uint32_t scale = 1u << lv.l;
      for (const auto& s : supports) {
        const uint32_t fix = uint32_t(s.fixX) | (uint32_t(s.fixY) << 1) | (uint32_t(s.fixZ) << 2);
        auto range = [&](int axis, uint32_t n) {
          const double lo = s.rect[axis] - 1e-9, hi = s.rect[axis + 3] + 1e-9;
          uint32_t a = 0, b = n + 1;
          while (a < b && double(a) / n < lo) ++a;
          while (b > a && double(b - 1) / n > hi) --b;
          return std::pair{a / scale, a < b ? ceilDiv(b - 1, scale) + 1 : 0u};
        };
        const auto [x0, x1] = range(0, g.nx);
        const auto [y0, y1] = range(1, g.ny);
        const auto [z0, z1] = range(2, g.nz);
        for (uint32_t z = z0; z < z1; ++z) for (uint32_t y = y0; y < y1; ++y) {
          const uint64_t row = (uint64_t(z) * lv.nny + y) * lv.maskStride;
          for (uint32_t x = x0; x < x1; ++x) mask[row + (x >> 3)] &= ~(fix << (4 * (x & 7)));
        }
      }
      queue.WriteBuffer(lv.MASK, 0, mask.data(), mask.size() * 4);
    }
  }

  bool setLoad(const Load& ld) {
    if (useRibbonLoad) { useRibbonLoad = false; passes.reset(); }
    load = ld;
    // The node weights on each axis sum to length + one. A point
    // force is the limiting case, with linear weights in all three axes.
    auto axis = [&](double c, double w, uint32_t n) {
      w = std::max(0., w);
      auto bound = [&](double x) {
        return float(std::clamp(useLoadPad() ? jsnum::round(x) : x, 0., double(n)));
      };
      return std::pair{bound(c * n - w / 2), bound(c * n + w / 2)};
    };
    const auto [x0, x1] = axis(ld.cx, ld.w * g.nx, g.nx);
    const auto [z0, z1] = axis(ld.cz, ld.wz >= 0 ? ld.wz * g.nz : ld.w * g.nx, g.nz);
    double y = std::clamp(ld.cy * g.ny, 0., double(g.ny));
    if (useLoadPad() && !o.surfacePad) y = jsnum::round(y);
    const float fy = float(-ld.F / ((x1 - x0 + 1) * (z1 - z0 + 1)));
    const Patch next{x0, float(y), z0, fy, x1, float(y), z1};
    if (patchCurrent && patch == next) return false;
    patchCurrent = true;
    queue.WriteBuffer(loadU, 0, &next, sizeof next);
    patch = next;
    local = 0;  // even a bare patch edit needs a fresh residual and active set
    updateLoadPad();
    if (initialized && (useLoadPad() || o.followLoad)) controlsPending = true;
    return true;
  }

  void updateLoadPad() {
    const int64_t pad = std::max(0, o.loadPad);
    if (!pad || !patch) {
      padBox.reset();
      const Box empty{1, 0, 0, 0, 0, 0, 0, 0};
      queue.WriteBuffer(padU, 0, &empty, sizeof empty);
      return;
    }
    const int64_t nelx = g.nx, nely = g.ny, nelz = g.nz, iy = int64_t(patch->y0);
    const int64_t x0 = std::min(int64_t(patch->x0), nelx - 1);
    const int64_t x1 = std::clamp(int64_t(patch->x1) - 1, x0, nelx - 1);
    const int64_t z0 = std::min(int64_t(patch->z0), nelz - 1);
    const int64_t z1 = std::clamp(int64_t(patch->z1) - 1, z0, nelz - 1);
    int64_t y0, y1;
    if (o.surfacePad) {
      // The slab may have a partially filled cell on each face.
      y0 = std::max<int64_t>(0, iy - pad);
      y1 = std::max<int64_t>(0, int64_t(std::ceil(patch->y0)) - 1);
    } else {
      y0 = std::clamp<int64_t>(iy - (pad + 1) / 2, 0, std::max<int64_t>(0, nely - pad));
      y1 = std::min(nely - 1, y0 + pad - 1);
    }
    const float fraction = patch->y0 - iy;
    const float bottom = o.surfacePad ? (y1 - y0 < pad ? 1.f : 1.f - fraction) : 0.f;
    const float top = o.surfacePad ? (fraction > 0 && patch->y0 >= 1 ? fraction : 1.f) : 0.f;
    padBox = Box{uint32_t(x0), uint32_t(x1), uint32_t(y0), uint32_t(y1), uint32_t(z0), uint32_t(z1), bottom, top};
    queue.WriteBuffer(padU, 0, &*padBox, sizeof(Box));
  }

  // Restore the old pad before warping, then save and impose the new one.
  // Growing the pad can require distinct buffers for the two operations.
  void movePad(Ops& out, Ops& beforeWarp) {
    const auto next = useRegions ? std::nullopt : padBox;
    const auto before = padSave;
    const uint32_t pad = uint32_t(std::max(1, o.loadPad));
    const uint64_t cap = uint64_t(g.nx) * g.nz * (pad + o.surfacePad);
    if (next && padSaveCap < cap) {
      padSave = buf(cap * 4);
      padSaveCap = cap;
    }
    if (padPrev) queue.WriteBuffer(downPadU, 0, &*padPrev, sizeof(Box));
    const uint64_t nwg = (padSaveCap + 255) / 256;
    const uint32_t wx = uint32_t(std::min<uint64_t>(nwg, 32768)), wy = ceilDiv(nwg, wx);
    auto op = [&](const char* mode, const wgpu::Buffer& saved, const wgpu::Buffer& box) {
      return op3D("padmove", 0, {{"MODE", mode}, {"MASK", "1"}}, dpWords(), {{1, phi}, {2, saved}}, wx, wy, 1, {{8, box}});
    };
    if (padPrev) beforeWarp.push_back(op("restore", before, downPadU));
    if (next) out.push_back(op("save", padSave, padU));
    padPrev = next;
  }

  // ---------------------------------------------------------------- prescribed regions and the ribbon load
  void ensureRegionBuffers(bool needRibbonLoad) {
    if (!regMask) {
      regMask = buf(4ull * g.nx * g.nz * ceilDiv(g.ny, 32));
      phiSave = buf(N * 4);
      regU = uniform(64 + Solver::kMaxPrimitives * 48);
    }
    if (needRibbonLoad && !loadTexView) {
      wgpu::TextureDescriptor td;
      td.label = "topopt.solver.loadMap";
      td.size = {levels[0].nnx, levels[0].nnz, 1};
      td.format = wgpu::TextureFormat::R32Uint;
      td.usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::StorageBinding;
      loadTexView = device.CreateTexture(&td).CreateView();
    }
  }

  // the primitives with their bounding boxes (the kernel culls with them), and for a ribbon load the node range of
  // the loaded ribbons
  void writeRegionUniforms(bool initOnly) { writeRegionUniforms(initOnly, regU); }
  void writeRegionUniforms(uint32_t initOnly, const wgpu::Buffer& target) {
    const std::vector<Primitive>& prims = lastPrims;
    const bool ribbonLoad = useRibbonLoad;
    const double h = 1.0 / g.ny;
    const size_t count = std::min(prims.size(), Solver::kMaxPrimitives);
    std::vector<uint32_t> u(16 + Solver::kMaxPrimitives * 12, 0u);
    auto putF = [&](size_t word, double v) { const float fv = float(v); std::memcpy(&u[word], &fv, 4); };
    double gMin[3] = {1e9, 1e9, 1e9}, gMax[3] = {-1e9, -1e9, -1e9};
    const Level& lv0 = levels[0];
    double lix0 = lv0.nnx, lix1 = 0, liy0 = lv0.nny, liy1 = 0, liz0 = lv0.nnz, liz1 = 0;
    bool hasLoaded = false;
    auto cl = [](double v, double n) { return std::min(n - 1, std::max(0.0, v)); };
    for (size_t k = 0; k < count; k++) {
      const Primitive& pr = prims[k];
      const size_t off = 16 + k * 12;
      const auto& a = pr.a;
      const auto& b = pr.kind == Primitive::Kind::Sphere ? pr.a : pr.b;
      const bool ribbon = pr.kind == Primitive::Kind::Ribbon;
      const bool coarse = ribbon && lv0.l > 0;
      const double r = pr.r, t = coarse ? std::max(pr.t, h) : pr.t;
      const double width = coarse && r > 0 ? std::max(pr.headroomWidthFrac, 1 + o.coarseVoidStrip * h / r) : pr.headroomWidthFrac;
      // The region shader projects the ribbons once per column. Only the
      // remaining primitives need testing along each row of cells.
      if (!ribbon) u[6 + k / 32] |= 1u << (k % 32);
      putF(off + 0, a[0]); putF(off + 1, a[1]); putF(off + 2, a[2]); putF(off + 3, r);
      putF(off + 4, b[0]); putF(off + 5, b[1]); putF(off + 6, b[2]); putF(off + 7, t);
      const double hrCells = ribbon && pr.headroom > 0 ? std::min(65535.0, std::max(0.0, jsnum::round(pr.headroom / h))) : 0;
      const double hrFracU = ribbon && width > 0 ? std::min(65535.0, std::max(1.0, jsnum::round(width * 1000))) : 0;
      const uint32_t extra = hrCells > 0 ? ((uint32_t(hrFracU) << 16) | uint32_t(hrCells)) : 0;
      u[off + 8] = uint32_t(pr.kind); u[off + 9] = uint32_t(pr.role); u[off + 10] = pr.flags; u[off + 11] = extra;
      double x0, y0, z0, x1, y1, z1;
      if (pr.kind == Primitive::Kind::Box) {
        x0 = std::min(a[0], b[0]); y0 = std::min(a[1], b[1]); z0 = std::min(a[2], b[2]);
        x1 = std::max(a[0], b[0]); y1 = std::max(a[1], b[1]); z1 = std::max(a[2], b[2]);
      } else if (ribbon) {
        const double hrMul = hrCells > 0 && hrFracU > 0 ? std::max(1.0, hrFracU * 0.001) : 1;
        const double pad = r * hrMul + h;
        x0 = std::min(a[0], b[0]) - pad; x1 = std::max(a[0], b[0]) + pad;
        z0 = std::min(a[2], b[2]) - pad; z1 = std::max(a[2], b[2]) + pad;
        y0 = std::min(a[1], b[1]) - t - 2 * h; y1 = std::max(a[1], b[1]) + (hrCells + 2) * h;
        if (ribbonLoad && (pr.flags & Primitive::kLoaded)) {
          hasLoaded = true;
          const double thickC = std::max(1.0, jsnum::round(t / h));
          lix0 = std::min(lix0, cl(std::floor(x0 / h) - 1, lv0.nnx));
          lix1 = std::max(lix1, cl(std::ceil(x1 / h) + 1, lv0.nnx));
          liy0 = std::min(liy0, cl(std::floor(std::min(a[1], b[1]) / h) - 2, lv0.nny));
          liy1 = std::max(liy1, cl(std::max(std::ceil(std::max(a[1], b[1]) / h) + 2, thickC + 1), lv0.nny));
          liz0 = std::min(liz0, cl(std::floor(z0 / h) - 1, lv0.nnz));
          liz1 = std::max(liz1, cl(std::ceil(z1 / h) + 1, lv0.nnz));
        }
      } else if (pr.kind == Primitive::Kind::Capsule) {
        x0 = std::min(a[0], b[0]) - r; x1 = std::max(a[0], b[0]) + r;
        y0 = std::min(a[1], b[1]) - r; y1 = std::max(a[1], b[1]) + r;
        z0 = std::min(a[2], b[2]) - r; z1 = std::max(a[2], b[2]) + r;
      } else {
        x0 = a[0] - r; x1 = a[0] + r; y0 = a[1] - r; y1 = a[1] + r; z0 = a[2] - r; z1 = a[2] + r;
      }
      gMin[0] = std::min(gMin[0], x0); gMin[1] = std::min(gMin[1], y0); gMin[2] = std::min(gMin[2], z0);
      gMax[0] = std::max(gMax[0], x1); gMax[1] = std::max(gMax[1], y1); gMax[2] = std::max(gMax[2], z1);
    }
    if (count == 0) { for (int i = 0; i < 3; i++) { gMin[i] = 1; gMax[i] = 0; } }
    else { for (int i = 0; i < 3; i++) { gMin[i] -= 2 * h; gMax[i] += 2 * h; } }
    u[0] = g.nx; u[1] = g.ny; u[2] = g.nz; u[3] = uint32_t(count);
    putF(4, h); u[5] = initOnly;
    putF(8, gMin[0]); putF(9, gMin[1]); putF(10, gMin[2]); putF(11, lv0.nnz);
    putF(12, gMax[0]); putF(13, gMax[1]); putF(14, gMax[2]); putF(15, lastTotalF);
    queue.WriteBuffer(target, 0, u.data(), (16 + count * 12) * 4);
    if (ribbonLoad) {
      if (!hasLoaded) { lix0 = 1; lix1 = 0; liy0 = 1; liy1 = 0; liz0 = 1; liz1 = 0; }
      const Patch bounds{float(lix0), float(liy0), float(liz0), 0.f, float(lix1), float(liy1), float(liz1)};
      queue.WriteBuffer(loadU, 0, &bounds, sizeof bounds);
    }
  }
  // re-evaluates the region mask; restores the design where a region left, saves it where one arrived
  Op opRegionUpdate() { return opRegionUpdate(regU); }
  Op opRegionUpdate(const wgpu::Buffer& uniforms) {
    Op op = opOf(pipe("regupd", 0), {}, uniforms, {{1, phi}, {2, phiSave}, {3, regMask}},
                 ceilDiv(g.nx, 32), ceilDiv(g.ny, 32), ceilDiv(g.nz, 4));
    op.name = "regupd @L0"; op.bytes = phi.GetSize() + phiSave.GetSize() + regMask.GetSize();
    return op;
  }
  // The continuous top elevation per loaded column and the force per unit weight.
  void ribbonLoad(Ops& out) {
    const Level& lv0 = levels[0];
    const uint32_t gx = ceilDiv(lv0.nnx, 16), gz = ceilDiv(lv0.nnz, 16);
    out.push_back(opOf(pipe("loadmap", 0), {}, regU, {{1, lv0.MASK}, {2, loadTexView}, {3, part}}, gx, gz, 1));
    out.back().name = "loadmap @L0";
    out.push_back(sum(gx * gz, SL_LOAD, lastTotalF));
  }
  void setPrimitives(std::span<const Primitive> prims, const RegionOptions& ro) {
    if (prims.size() > Solver::kMaxPrimitives) throw std::invalid_argument("topopt::Solver: too many primitives");
    ensureRegionBuffers(ro.ribbonLoad);
    if (!useRegions || useRibbonLoad != ro.ribbonLoad) passes.reset();
    useRegions = true;
    useRibbonLoad = ro.ribbonLoad;
    if (useRibbonLoad) patchCurrent = false;
    else if (!patchCurrent && patch) setLoad(load);
    lastPrims.assign(prims.begin(), prims.end());
    lastTotalF = ro.totalF;
    writeRegionUniforms(false);
    if (!initialized) return;  // init() evaluates the regions
    controlsPending = true;  // recorded at the start of the next update (see encodeControls)
  }
  void clearRegions() {
    if (!useRegions && !useRibbonLoad) return;
    // An empty mask restores the previous free design. The ribbon
    // shared the patch uniform, so restore the load too.
    const bool ribbon = useRibbonLoad;
    useRegions = useRibbonLoad = false;
    lastPrims.clear();
    writeRegionUniforms(false);
    if (ribbon && patch) setLoad(load);
    controlsPending = initialized;
    passes.reset();
  }
  Binds loadBinds() const { return useRibbonLoad ? Binds{{9, loadU}, {10, loadTexView}} : Binds{{9, loadU}}; }

  wgpu::TextureView volume(uint32_t x, uint32_t y, uint32_t z, wgpu::TextureFormat format = wgpu::TextureFormat::R32Uint) {
    wgpu::TextureDescriptor td;
    td.dimension = wgpu::TextureDimension::e3D;
    td.size = {x, y, z};
    td.format = format;
    td.usage = wgpu::TextureUsage::StorageBinding | wgpu::TextureUsage::TextureBinding;
    return device.CreateTexture(&td).CreateView();
  }

  // Local relaxation only needs the bricks around material, strained
  // void and the current load. The smooth correction still propagates globally.
  Ops activityOps() {
    const auto& h = levels[0];
    const auto wx = ceilDiv(g.nx, 128), by = g.ny / 4, bz = g.nz / 4;
    if (!activeBricks) {
      occupiedBricks = volume(wx, by, bz);
      activeBricks = volume(wx, by, bz);
      ensureBasis();
    }
    // Compare strain over four cells to the curvature at zero phase.
    const double well = o.volPenalty / double(N) + o.gamma / (SIGMA * g.ny * g.ny * o.eps);
    const double onset = 16 * Cref * well / std::max(o.e0 - o.emin, 1.e-30);
    auto words = gridWords(h);
    words.insert(words.end(), {F(o.sparsePhiTol), F(onset)});
    Binds b{{1, phi}, {2, occupiedBricks}, {3, V}, {4, low}, {5, S}};
    if (!useRibbonLoad) b.emplace_back(9, loadU);
    Ops out;
    out.push_back(op3D("brickscan", 0, {{"PATCH", b01(!useRibbonLoad)}}, words, b, wx, by, bz));
    out.push_back(op3D("brickdil", 0, {}, {U(std::clamp(o.sparseRings, 1, 31))}, {{1, occupiedBricks}, {2, activeBricks}},
                       ceilDiv(wx, 4), ceilDiv(by, 4), ceilDiv(bz, 4)));

    // Each workgroup tests a single texel at its own coordinates.
    // Restriction reads a preceding node and element energy the next one.
    auto mark = [&](wgpu::TextureView& map, uint32_t xy, uint32_t z, bool nodes, uint32_t lo, uint32_t hi) {
      const auto nx = ceilDiv(g.nx + nodes, xy), ny = ceilDiv(g.ny + nodes, xy), nz = ceilDiv(g.nz + nodes, z);
      if (!map) map = volume(nx, ny, nz);
      out.push_back(op3D("tileflag", 0, {}, {U(g.nx), U(g.ny), U(g.nz), U(lo), U(xy), U(xy), U(z), U(hi)},
                         {{1, activeBricks}, {2, map}}, ceilDiv(nx, 8), ceilDiv(ny, 4), ceilDiv(nz, 4)));
    };
    mark(tNode, 15, h.bz, true, 0, 0);
    mark(tCoarse, 14, 2 * h.bzC, true, 1, 0);
    mark(tElem, 16, h.bz, false, 0, 1);
    mark(tDesign, 16, h.bz, false, 0, 0);
    return out;
  }
  Op fill(const wgpu::Buffer& Y, uint64_t words, Word value = U(0), uint32_t start = 0) {
    return opThreads("setu", 0, {}, {U(double(words)), value, U(start), U(0)}, {{1, Y}}, words);
  }
  Op sum(uint32_t groups, uint32_t slot, double totalF = 0) {
    return op3D("sum", 0, {}, {U(groups), U(slot), F(totalF)}, {{1, part}, {2, S}}, 1, 1, 1);
  }

  // ---------------------------------------------------------------- uniform words
  Words gridWords(const Level& lv) const {
    return {U(lv.nex), U(lv.ney), U(lv.nez), U(lv.nnx), U(lv.nny), U(lv.nnz), U(lv.stride), U(double(lv.nPlane))};
  }
  Words dpWords() const {
    return {U(g.nx), U(g.ny), U(g.nz), U(double(N)), F(o.emin), F(o.e0), F(o.volPenalty / double(N)),
            F(o.gamma / (SIGMA * g.ny * g.ny)), F(o.eps), F(o.mmMove), F(o.sdsTau), F(o.scaleMax)};
  }

  // ---------------------------------------------------------------- state kernels
  // The first and last sweep use the same operators as the interior.
  // At the active level the RHS is the applied load and X is persistent.
  Op opJac0(uint32_t l, const wgpu::Buffer& Y, double omega) {
    const auto& h = levels[l];
    auto words = gridWords(h);
    words.push_back(F(omega));
    Binds b{{1, h.b}, {2, h.E}, {3, h.MASK}, {4, Y}};
    return op3D("jac0", l, {}, words, b, ceilDiv(h.nnx, 16), ceilDiv(h.nny, 16), h.nnz);
  }

  Op opResidual(uint32_t l, const wgpu::Buffer& X, bool sparse = false) {
    const auto &h = levels[l], &c = levels[l + 1];
    auto words = gridWords(h);
    words.insert(words.end(), {U(c.nnx), U(c.nny), U(c.nnz)});
    Flags flags;
    Binds b{{1, X}, {2, l ? h.b : r}, {3, h.E}, {4, h.MASK}, {5, c.MASK}, {6, c.b}};
    if (!l) {
      b.emplace_back(7, S);
      flags.emplace_back("TOP", "1");
      if (useRibbonLoad) flags.emplace_back("RIBBON", "1");
      b.emplace_back(9, loadU);
      if (useRibbonLoad) b.emplace_back(10, loadTexView);
    }
    if (sparse) {
      flags.emplace_back("SPARSE", "1");
      b.emplace_back(11, tCoarse);
      b.emplace_back(13, activeBricks);
      b.emplace_back(12, low);
    }
    return op3D("resrest", l, flags, words, b, ceilDiv(c.nnx, 7), ceilDiv(c.nny, 7), ceilDiv(c.nnz, h.bzC));
  }

  Op opSmooth(uint32_t l, const wgpu::Buffer& X, const wgpu::Buffer& Y, double omega,
              const wgpu::Buffer& xc = nullptr, bool sparse = false, bool momentum = false) {
    const auto& h = levels[l];
    auto words = gridWords(h);
    words.insert(words.end(), {F(omega), U(h.nex / 2 + 1), U(h.ney / 2 + 1), U(h.nez / 2 + 1)});
    Binds b{{2, l ? h.b : r}, {3, h.E}, {4, h.MASK}, {5, Y}};
    Flags flags;
    if (momentum) {
      b.emplace_back(8, S);
      flags.emplace_back("INERTIA", "1");
    }
    if (l) b.emplace_back(1, X);
    else {
      flags.emplace_back("TOP", "1");
      b.emplace_back(7, part);
    }
    if (xc) {
      flags.emplace_back("PROLONG", "1");
      b.emplace_back(6, xc);
    }
    if (sparse) {
      flags.emplace_back("SPARSE", "1");
      b.emplace_back(11, tNode);
      b.emplace_back(13, activeBricks);
    }
    return op3D("bjac", l, flags, words, b, ceilDiv(h.nnx, 15), ceilDiv(h.nny, 15), ceilDiv(h.nnz, h.bz));
  }

  std::array<uint32_t, 3> elemGroups() const {
    return {ceilDiv(g.nx, 16), ceilDiv(g.ny, 16), ceilDiv(g.nz, levels[0].bz)};
  }

  // Recover the actual displacement on the touched elements. Store
  // E(phi)^2 * u.K0.u / Cref for all subsequent design relaxations.
  void energy(Ops& out, bool sparse) {
    const auto& h = levels[0];
    const auto gr = elemGroups();
    auto words = gridWords(h);
    words.push_back(F(Cref > 0 ? 1 / Cref : 1));
    const auto groups = gr[0] * gr[1] * gr[2];
    if (sparse) out.push_back(fill(part, 4 * groups));
    Binds b{{1, V}, {3, E}, {4, h.MASK}, {5, S}, {7, AE}, {8, part}};
    Flags flags;
    if (useRibbonLoad) flags.emplace_back("RIBBON", "1");
    if (sparse) {
      flags.emplace_back("SPARSE", "1");
      b.emplace_back(11, tElem);
      b.emplace_back(12, low);
    }
    out.push_back(op3D("energy", 0, flags, words, b, gr[0], gr[1], gr[2], loadBinds()));
    out.push_back(sum(groups, SL_FF));
  }

  Op opPoolE(uint32_t l) {
    const auto &h = levels[l - 1], &c = levels[l];
    return opThreads("poolE", l, {}, {U(c.nex), U(c.ney), U(c.nez), U(double(c.neP))},
                     {{1, h.E}, {2, c.E}}, c.neP);
  }
  Op interpOp() { return opThreads("interpE16", 0, {}, dpWords(), {{1, phi}, {2, E}}, levels[0].neP); }
  Ops hierarchyOps() {
    Ops out;
    for (uint32_t l = 2; l < levels.size(); l++) out.push_back(opPoolE(l));
    return out;
  }

  // Fourth-kind Chebyshev roots, in reverse order on the way down.
  // On the smallest grid just apply the longer polynomial once.
  wgpu::Buffer coarseCycle(Ops& out, uint32_t l) {
    const Level& lv = levels[l];
    const bool last = l + 1 == levels.size();
    static const std::string degs = std::getenv("TOPOPT_DEG") ? std::getenv("TOPOPT_DEG") : "";  // per level from 1 on, e.g. "2344"; the last one repeats
    static const uint64_t smallCells = std::getenv("TOPOPT_DEG_CELLS") ? std::strtoull(std::getenv("TOPOPT_DEG_CELLS"), nullptr, 10) : 0;
    static const int smallDeg = std::getenv("TOPOPT_DEG_SMALL") ? std::atoi(std::getenv("TOPOPT_DEG_SMALL")) : 6;
    int deg = degs.empty() ? (l == 1 ? 1 : CHEB_DEGC) : degs[std::min<size_t>(l - 1, degs.size() - 1)] - '0';
    if (smallCells > 0) deg = uint64_t(lv.nex) * lv.ney * lv.nez <= smallCells ? smallDeg : CHEB_DEGC;
    deg = last ? 6 : std::clamp(deg, 1, 8);
    auto weight = [&](int j) {
      if (deg == 1) return 1.77 / radius;
      const double x = std::sin(3.14159265358979323846 * j / (2 * deg + 1));
      return 1 / (radius * (last ? 1.0 : 0.95) * x * x);
    };
    const wgpu::Buffer bufs[2] = {lv.xA, lv.xB};
    int cur = 1;
    out.push_back(opJac0(l, bufs[cur], weight(deg)));
    for (int s = 1; s < deg; s++) {
      out.push_back(opSmooth(l, bufs[cur], bufs[1 - cur], weight(deg - s)));
      cur ^= 1;
    }
    if (last) return bufs[cur];
    out.push_back(opResidual(l, bufs[cur]));
    const wgpu::Buffer xc = coarseCycle(out, l + 1);
    // A one-sweep level has not touched xA yet. On the first such
    // level we can carry the last correction without a history buffer.
    for (int s = 0; s < deg; s++) {
      out.push_back(opSmooth(l, bufs[cur], bufs[1 - cur], weight(s + 1), s == 0 ? xc : nullptr, false, l == 1 && deg == 1));
      cur ^= 1;
    }
    return bufs[cur];
  }

  // The last sweep adds the correction in the local basis. The smooth
  // part advances on the whole domain, including inactive bricks.
  void stateStep(Ops& out, bool sparse = false) {
    const auto &h = levels[0], &c = levels[1];
    const auto nx = ceilDiv(h.nnx, 15), ny = ceilDiv(h.nny, 15), nz = ceilDiv(h.nnz, h.bz);
    if (sparse) out.push_back(fill(c.b, c.b.GetSize() / 4));
    out.push_back(opResidual(0, V, sparse));
    const auto xc = coarseCycle(out, 1);
    if (sparse) out.push_back(fill(part, 4 * nx * ny * nz));
    // Keep the highest-frequency error modes from changing sign on each sweep.
    out.push_back(opSmooth(0, nullptr, V, 1.0 / radius, xc, sparse));
    out.push_back(sum(nx * ny * nz, SL_RZ));
    if (sparse) {
      out.push_back(op3D("advance", 0, {}, gridWords(c), {{1, low}, {2, xc}},
                         ceilDiv(c.nnx, 32), ceilDiv(c.nny, 4), c.nnz));
    }
    energy(out, sparse);
  }

  // ---------------------------------------------------------------- design kernels
  // cells that the design step must not move: 0 none, 1 the load pad (a box in a uniform), 2 the region mask
  int maskMode() const { return useRegions ? 2 : (useLoadPad() ? 1 : 0); }
  void bindMask(int mode, Binds& binds, Binds& extra) const {
    if (mode == 2) binds.emplace_back(8, regMask);
    else if (mode == 1) extra.emplace_back(8, padU);
  }

  // Restrict the weighted fine gradient with the transpose of the
  // trilinear stencil. Cache the old design while reading it so
  // independent tiles can update phi in place on the return sweep.
  void gradient(Ops& out, bool sparse = false) {
    const int mode = maskMode();
    const auto tile = elemGroups();
    Binds b{{1, phi}, {2, AE}, {3, dX}, {4, S}, {5, part}, {6, phiR}}, extra;
    bindMask(mode, b, extra);
    Flags flags{{"MASK", std::to_string(mode)}};
    if (sparse) {
      flags.emplace_back("SPARSE", "1");
      extra.emplace_back(11, tDesign);
    }
    out.push_back(op3D("gradbx", 0, flags, dpWords(), b, tile[0], tile[1], tile[2], extra));
    out.push_back(sum(tile[0] * tile[1] * tile[2], SL_STATS + 3));
  }

  const Program& program() {
    if (passes) return *passes;
    Program p;
    if (o.sparse) {
      p.activity = activityOps();
      p.activity.push_back(fill(dX, N / 4));
    }
    p.state = hierarchyOps();
    stateStep(p.state, o.sparse);
    auto& d = p.design;
    gradient(d, o.sparse && o.scaleMax > 0);
    if (o.scaleMax <= 0) return passes.emplace(std::move(p));
    const auto& c = levels[1];
    d.push_back(op3D("transfer", 0, {}, dpWords(), {{1, dX}, {2, correction}}, ceilDiv(c.nex, 64), c.ney / 2, c.nez));
    const auto gr = elemGroups();
    Binds b{{1, phiR}, {2, AE}, {3, correction}, {4, S}, {5, phi}, {6, E}, {7, c.E}}, extra{{9, interp}};
    Flags flags{{"MASK", std::to_string(maskMode())}};
    bindMask(maskMode(), b, extra);
    if (o.sparse) {
      flags.emplace_back("SPARSE", "1");
      extra.emplace_back(11, tDesign);
    }
    d.push_back(op3D("sri", 0, flags, dpWords(), b, gr[0], gr[1], gr[2], extra));
    return passes.emplace(std::move(p));
  }

  void prepare(double ref) {
    initialized = true;
    Cref = ref;
    local = 0;
    passes.reset();
    program();
    previous = loadProfile();
    if (useLoadPad()) pipe("padmove", 0, {{"MODE", "restore"}, {"MASK", "1"}});
    if (o.followLoad) {
      if (o.sparse) pipe("compose", 0, {{"SNAPSHOT", "0"}});
      pipe("follow", 0, {{"REGIONS", "0"}});
      if (useRegions) pipe("follow", 0, {{"REGIONS", "1"}});
    }
  }

  void imposeControls(const wgpu::CommandEncoder& enc, const PassTimestamps& ts, Ops& ops, const char* name) {
    controlsPending = false;
    padPrev.reset();
    appliedMask = maskMode();
    if (!useRegions && regMask) enc.ClearBuffer(regMask);
    if (useRegions) {
      // as in init: the regions are evaluated on the fresh design, there is nothing to restore under them
      if (!regUInit) regUInit = uniform(64 + Solver::kMaxPrimitives * 48);
      writeRegionUniforms(initialized ? 2 : 1, regUInit);
      ops.push_back(opRegionUpdate(regUInit));
    } else if (useLoadPad()) {
      // The initial pad is backed by void. Later restrictions save the free material.
      updateLoadPad();
      movePad(ops, ops);
      if (!initialized) {
        encode(enc, {{name, ops}}, ts);
        ops.clear();
        enc.ClearBuffer(padSave);
      }
    }
  }
  // Work with the free design beneath prescribed pads and regions. Retain
  // a copy of it and of the restriction so a null update is the identity.
  Op freeOp(bool down, Field& c) {
    Field& src = down ? *this : c;
    const int mode = src.appliedMask;
    Binds binds{{1, src.phi}, {2, down ? gpu::Res(c.phi) : gpu::Res(correction)}, {4, c.phiBase}}, extra;
    if (down) binds.emplace_back(5, phiR);
    if (mode == 2) {
      if (down) binds.emplace_back(3, src.phiSave);
      binds.emplace_back(8, src.regMask);
    }
    if (mode == 1) {
      if (down) {
        queue.WriteBuffer(src.downPadU, 0, &*src.padPrev, sizeof(Box));
        binds.emplace_back(3, src.padSave);
      }
      extra.emplace_back(8, down ? src.downPadU : src.padU);
    }
    return op3D("downphi", 0, {{"MASK", std::to_string(mode)}, {"DOWN", b01(down)}},
                {U(src.g.nx), U(src.g.ny), U(src.g.nz)}, binds,
                ceilDiv(c.g.nx, 64), ceilDiv(c.g.ny, 4), c.g.nz, extra);
  }

  // Hierarchical basis: u = scale * (V + P low). Only the
  // coincident nodes are needed for a change of optimization depth.
  void ensureBasis() {
    if (!low) low = buf(levels[1].nn * 16);
  }

  Op basis(Field& c, bool down) {
    const auto &f = levels[0], &h = levels[1];
    ensureBasis();
    Binds b{{1, V}, {2, c.V}, {3, low}, {4, h.MASK}, {5, S}};
    if (!down) {
      c.ensureBasis();
      b.emplace_back(6, c.S);
      b.emplace_back(7, c.low);
      buffered = true;
    }
    return op3D("basis", 0, {{"DOWN", b01(down)}},
                {U(h.nnx), U(h.nny), U(h.nnz), U(h.stride), U(double(h.nPlane)), U(f.nny), U(f.stride), U(double(f.nPlane))},
                b, ceilDiv(h.nnx, 32), ceilDiv(h.nny, 4), h.nnz);
  }

  // A geometric warp resamples u itself. The diagnostics use a scaled
  // copy in the shared scratch buffer and leave the iterate untouched.
  void compose(Ops& out, bool snapshot = false) {
    if (!buffered && !snapshot) return;
    const auto& h = levels[0];
    ensureBasis();
    Binds b{{1, V}, {2, h.MASK}, {12, low}};
    if (snapshot) {
      b.emplace_back(3, r);
      b.emplace_back(4, S);
    }
    out.push_back(op3D("compose", 0, {{"SNAPSHOT", b01(snapshot)}}, gridWords(h), b,
                       ceilDiv(h.nnx, 32), ceilDiv(h.nny, 4), h.nnz));
    if (!snapshot) {
      out.push_back(fill(low, low.GetSize() / 4));
      buffered = false;
    }
  }

  // The suffix may have served another level since the last relaxation.
  // Rebuild its material and its element weights before using them.
  void refresh(Ops& out) {
    local = 0;
    out.push_back(fill(S, 1, F(0), SL_INERTIA));
    if (useRibbonLoad) ribbonLoad(out);
    out.push_back(interpOp());
    out.push_back(opPoolE(1));
    if (o.sparse) out.push_back(fill(AE, levels[0].neP));
  }

  void restrictTo(Field& c, const wgpu::CommandEncoder& enc, const PassTimestamps& ts) {
    Ops ops{freeOp(true, c), basis(c, true), fill(c.S, 1, F(1), SL_SCALE)};
    // The injected coefficients overwrite c.V. Discard the old
    // background, including corrections left by diagnostic snapshots.
    if (c.buffered) {
      ops.push_back(fill(c.low, c.low.GetSize() / 4));
      c.buffered = false;
    }
    if (o.followLoad && previous.size() == g.nx + 1) {
      c.previous.resize(c.g.nx + 1);
      for (uint32_t x = 0; x <= c.g.nx; ++x) {
        for (int i = 0; i < 3; ++i) c.previous[x][i] = 0.5f * previous[2 * x][i];
      }
      c.followLoad(enc, ts, ops, "restrict", true);
    }
    c.imposeControls(enc, ts, ops, "restrict");
    c.refresh(ops);
    encode(enc, {{"restrict", ops}}, ts);
  }

  void correctFrom(Field& c, const wgpu::CommandEncoder& enc, const PassTimestamps& ts, bool resume) {
    Ops ops{freeOp(false, c), op3D("upphi", 0, {}, dpWords(), {{1, correction}, {2, phi}, {3, phiR}, {4, interp}},
                                    ceilDiv(g.nx, 64), ceilDiv(g.ny, 4), g.nz)};
    imposeControls(enc, ts, ops, "correct");
    if (resume) {
      ops.push_back(basis(c, false));
      if (!o.sparse) compose(ops);
      refresh(ops);
      if (o.followLoad) previous = loadProfile();
    }
    encode(enc, {{"correct", ops}}, ts);
  }

  // Load elevation and transverse position at each x. For the footbridge the
  // deck spans x, so a change of elevation can move an entire cross-section.
  using Profile = std::vector<std::array<float, 3>>;
  Profile previous;
  wgpu::Buffer motion;
  Profile loadProfile() const {
    const float n = float(g.ny);
    Profile p(g.nx + 1);
    if (!useRibbonLoad) {
      const float y = padBox && !o.surfacePad ? float(padBox->y0) : float(load.cy * n);
      std::fill(p.begin(), p.end(), std::array<float, 3>{y, float(load.cz * g.nz), float(load.cx * g.nx)});
    } else {
      for (const auto& r : lastPrims) {
        if (r.kind != Primitive::Kind::Ribbon || !(r.flags & Primitive::kLoaded) || r.b[0] <= r.a[0]) continue;
        const int lo = std::max(0, int(std::ceil(r.a[0] * n))), hi = std::min(int(g.nx), int(r.b[0] * n));
        for (int x = lo; x <= hi; ++x) {
          const double t = (x / double(n) - r.a[0]) / (r.b[0] - r.a[0]);
          p[x][0] = float(n * (r.a[1] + t * (r.b[1] - r.a[1])));
          // Follow part of a bend. Leave the solver room to reorient the struts.
          p[x][1] = float(0.7 * n * (r.a[2] + t * (r.b[2] - r.a[2])));
        }
      }
    }
    return p;
  }

  // Warm start, before imposing the new mask. Move the design and displacement
  // together, attenuating the shift towards the fixed supports.
  bool followLoad(const wgpu::CommandEncoder& enc, const PassTimestamps& ts, Ops& result, const char* name, bool bare = false) {
    if (!o.followLoad) return false;
    auto now = loadProfile();
    const bool moved = previous.size() == now.size() && previous != now;
    if (moved) {
      const bool floor = useLoadPad() || useRibbonLoad;
      // One motion per X node, then the patch centre and radii in Y/Z.
      // Keep these values out of the cached dispatch key during a drag.
      std::vector<std::array<float, 4>> shift(now.size() + 1);
      const float radius = float(load.w * g.nx * 0.5);
      shift.back() = {float(load.cy * g.ny), float(load.cz * g.nz), radius,
                      load.wz < 0 ? radius : float(load.wz * g.nz * 0.5)};
      const float start = std::max(1.f, float((load.cx - load.w / 2) * g.nx));
      for (uint32_t x = 0; x <= g.nx; x++) {
        const float t = std::min(1.f, x / start);
        const float w = floor ? 1.f : t * t * (3 - 2 * t);
        const float dy = previous[x][0] - now[x][0];
        const float dz = floor && !useRibbonLoad ? 0 : previous[x][1] - now[x][1];
        shift[x] = {dy * w, dz * w, floor ? now[x][0] : start, previous[x][2] - now[x][2]};
      }
      const auto bytes = shift.size() * sizeof(shift[0]);
      if (!motion) motion = buf(bytes);
      queue.WriteBuffer(motion, 0, shift.data(), bytes);
      const auto& h = levels[0];
      const bool masked = appliedMask == 2 && !bare;
      Binds b{{1, phi}, {2, V}, {3, motion}, {6, phiR}, {7, r}, {8, h.MASK}};
      if (masked) {
        b.emplace_back(4, regMask);
        b.emplace_back(5, phiSave);
        writeRegionUniforms(2, regU);
      }
      compose(result);
      result.push_back(op3D("follow", 0, {{"REGIONS", b01(masked)}},
                            {U(g.nx), U(g.ny), U(g.nz), U(h.stride), U(double(h.nPlane)), U(floor)},
                            b, ceilDiv(h.nnx, 32), ceilDiv(h.nny, 4), h.nnz));
      encode(enc, {{name, result}}, ts);
      result.clear();
      enc.CopyBufferToBuffer(r, 0, V, 0, h.nVec * 4);
      enc.CopyBufferToBuffer(phiR, 0, phi, 0, N * 4);
    }
    previous = std::move(now);
    return moved;
  }

  // Bare patches only change loadU. A warp or new mask needs updated material.
  void controls(const wgpu::CommandEncoder& enc, const PassTimestamps& ts) {
    if (!controlsPending && passes) return;
    Ops ctrl;
    bool warped = false;
    if (controlsPending) {
      Ops pad;
      if (maskMode() == 1 || appliedMask == 1) movePad(pad, ctrl);
      warped = followLoad(enc, ts, ctrl, "ctrl");
      if (useRegions || appliedMask == 2) ctrl.push_back(opRegionUpdate());
      ctrl.insert(ctrl.end(), pad.begin(), pad.end());
      appliedMask = maskMode();
    }
    if (!o.sparse) compose(ctrl);
    if (warped || !ctrl.empty() || !passes) {
      refresh(ctrl);
      encode(enc, {{"ctrl", ctrl}}, ts);
    }
    controlsPending = false;
    local = 0;
  }

  uint32_t local = 0;
  void relax(const wgpu::CommandEncoder& enc, const PassTimestamps& ts) {
    controls(enc, ts);
    const auto& p = program();
    if (o.scaleMax <= 0 || local % std::max(o.stateEvery, 1) == 0) {
      if (o.sparse) {
        encode(enc, {{"activity", p.activity}}, ts);
        buffered = true;
      }
      encode(enc, {{"state", p.state}}, ts);
    }
    // A frozen solve still needs volume and perimeter for the exact
    // design being audited. They won't change until another edit.
    if (o.scaleMax > 0 || local == 0) encode(enc, {{"design", p.design}}, ts);
    ++local;
  }

  Stats statsFrom(const std::vector<float>& Sv) {
    const double forceNorm = std::sqrt(std::max(0.f, Sv[SL_FF]));
    Stats st;
    const uint32_t b = SL_STATS;
    const double fv = Sv[b], rv = Sv[b + 1];
    st.C = (fv + rv) / Cref;  // variational estimate 2 f.v - v.K.v = f.v + r.v
    st.vol = Sv[b + 3];
    st.per = Sv[b + 4];
    st.J = st.C + st.vol + st.per;
    st.volFrac = double(Sv[b + 5]) / double(N);
    st.phiMean = double(Sv[b + 6]) / double(N);
    st.res = std::sqrt(std::max(double(Sv[b + 2]), 0.0)) / (forceNorm != 0 ? forceNorm : 1);
    return st;
  }
};

struct Solver::Impl {
  Kernels kernels;
  std::vector<Level> levels;
  std::vector<Field> fields;
  size_t depth = 0, lastLevel = 0;
  uint64_t iter = 0, lastMove = 0;
  int moveSteps = 0;
  bool edited = false, dirty = false;
  bool haveScene = false, ready = false;
  int initSteps = 0;
  Ops initBatch;
  Readback readback;
  Stats stats;
  uint64_t statsSerial = 0, statsIter = 0;
  size_t statsLevel = 0;

  Field& fine() { return fields.front(); }
  Field& current() { return fields[depth]; }

  void buildLevels(Grid g, const SolverParams& o) {
    uint32_t nex = g.nx, ney = g.ny, nez = g.nz;
    for (uint32_t l = 0;; l++) {
      Level lv;
      lv.l = l; lv.nex = nex; lv.ney = ney; lv.nez = nez;
      lv.nnx = nex + 1; lv.nny = ney + 1; lv.nnz = nez + 1;
      lv.nn = uint64_t(lv.nnx) * lv.nny * lv.nnz;
      lv.stride = ceilDiv(lv.nnx, 16) * 16;
      lv.nPlane = uint64_t(lv.stride) * lv.nny * lv.nnz;
      lv.nVec = 3 * lv.nPlane;
      lv.maskStride = ceilDiv(lv.nnx, 8);
      lv.maskWords = uint64_t(lv.maskStride) * lv.nny * lv.nnz;
      lv.neP = uint64_t(nex) * ney * ceilDiv(nez, 2);
      lv.bz = nez >= 64 ? 16 : 4;
      // A restriction tile spans twice this many fine z layers. Keep it local to the active set.
      lv.bzC = nez >= 64 ? 8 : 4;
      lv.eScale = pow2Floor(2048.0 / std::max(o.e0 * double(1u << l), 1e-30));
      levels.push_back(lv);
      // Pool to the last factor of two. Only the final z plane can
      // lack a partner, and the elasticity kernels read it by index.
      if (((nex | ney | nez) & 1u) || (l && std::max({nex, ney, nez}) <= 4)) break;
      nex /= 2; ney /= 2; nez /= 2;
    }
  }

  // A design relaxation here always uses the local mesh width. The
  // corresponding unit-cell displacement and compliance scale by 2^l.
  static SolverParams parameters(SolverParams p, size_t l) {
    if (l) {
      p.stateEvery = 1;
      p.scaleMax = p.scaleMax > 0 ? 1.55 : 0;
      if (p.loadPad) p.loadPad = (p.loadPad + (1 << l) - 1) >> l;
    }
    return p;
  }

  // Keep every field once allocated. Parameters can enable a deeper
  // cycle later, without rebuilding the hierarchy or losing the iterate.
  void ensureFields(const wgpu::Device& device, const SolverParams& params) {
    const size_t count = params.coarseStart2 ? 3 : (params.coarseStart || params.coarseOnMove ? 2 : 1);
    for (size_t l = fields.size(); l < count && l + 1 < levels.size(); ++l) {
      const auto& lv = levels[l];
      if ((lv.nex | lv.ney | lv.nez) & 3u) break;
      auto& s = fields.emplace_back(kernels);
      s.device = device;
      s.queue = device.GetQueue();
      s.levels = std::span(levels).subspan(l);
      s.o = parameters(params, l);
      if (!l) {
        s.workspace();
      }
      s.allocate(l ? &fine() : nullptr);
      if (l) {
        const auto& f = fine();
        if (f.patch) s.setLoad(f.load);
        if (f.useRegions) s.setPrimitives(f.lastPrims, {f.useRibbonLoad, f.lastTotalF});
        if (ready) s.prepare(std::ldexp(f.Cref, int(l)));
      }
    }
  }

  size_t target() const {
    const auto& o = fields.front().o;
    const uint64_t age = iter - lastMove;
    const int limit = edited ? std::min(o.coarseOnMove, moveSteps) : o.coarseStart;
    if (age >= uint64_t(std::max(0, limit))) return 0;
    const bool quarter = !edited && age < uint64_t(std::max(0, o.coarseStart2));
    return std::min<size_t>(fields.size() - 1, quarter ? 2 : 1);
  }

  void moved() {
    if (!ready) return;
    // Measure the excursion from the fine anchor in cells. A subcell
    // nudge only needs a short visit. Regions can change at fixed load.
    const auto& f = fine();
    if (!depth || !edited) moveSteps = 0;
    float distance = 0;
    if (f.o.followLoad && !f.previous.empty()) {
      const auto profile = f.loadProfile();
      for (size_t x = 0; x < profile.size(); ++x)
        for (int i = 0; i < 3; ++i) distance = std::max(distance, std::abs(f.previous[x][i] - profile[x][i]));
    }
    if (distance > 0) moveSteps = std::max(moveSteps, 2 + int(std::ceil(4 * distance)));
    else if (!moveSteps) moveSteps = f.o.coarseOnMove;
    edited = true;
    lastMove = iter;
    auto& next = fields[target()];
    // Discard momentum from the old load before the first state cycle.
    next.writeFloats(next.S, SL_INERTIA, {0, 0, 2});
  }

  void submitInit(Ops first = {}) {
    auto& s = current();
    auto enc = s.device.CreateCommandEncoder();
    if (!first.empty()) s.encode(enc, {{"init", first}});
    s.encode(enc, {{"solve", initBatch}});
    auto cmd = enc.Finish();
    s.queue.Submit(1, &cmd);
    readback.request(s.device, s.S);
    initSteps += 4;
  }

  void init() {
    ready = false;
    if (readback.result) readback = {};
    stats = {};
    statsSerial = 0;
    iter = lastMove = depth = lastLevel = 0;
    edited = dirty = false;
    lastLevel = depth = target();
    auto& s = current();
    if (!haveScene || !(s.patch || s.useRibbonLoad)) throw std::logic_error("topopt::Solver: missing supports or load");
    auto enc = s.device.CreateCommandEncoder();
    for (auto& f : fields) {
      f.initialized = f.buffered = false;
      f.Cref = 0;
      enc.ClearBuffer(f.V);
      enc.ClearBuffer(f.phiR);
      if (f.phiBase) enc.ClearBuffer(f.phiBase);
      f.writeFloats(f.S, SL_MOTION, {0, 1});
      if (f.low) enc.ClearBuffer(f.low);
    }
    Ops init{s.fill(s.phi, s.N, F(s.o.phi0))};
    s.imposeControls(enc, {}, init, "init");
    s.encode(enc, {{"init", init}});
    auto cmd = enc.Finish();
    s.queue.Submit(1, &cmd);
    Ops first;
    s.refresh(first);
    for (auto& op : s.hierarchyOps()) first.push_back(op);
    s.gradient(first);
    initSteps = 0;
    initBatch.clear();
    for (int step = 0; step < 4; step++) s.stateStep(initBatch);
    submitInit(first);
  }

  void finish(const std::vector<float>& sv) {
    const double fv = sv[SL_STATS];
    if (std::abs(sv[SL_RZ]) > 1e-7 * fv && initSteps < 36) {
      submitInit();
      return;
    }
    const double ref = std::ldexp(fv + sv[SL_STATS + 1], -int(depth));
    if (!(ref > 0) || !std::isfinite(ref)) throw std::runtime_error("topopt::Solver: invalid reference compliance");
    initBatch.clear();
    for (size_t i = 0; i < fields.size(); ++i) {
      auto& f = fields[i];
      f.prepare(std::ldexp(ref, int(i)));
      if (!i) continue;
      auto& h = fields[i - 1];
      h.ensureBasis();
      h.pipe("upphi", 0);
      if (!h.o.sparse) h.pipe("compose", 0, {{"SNAPSHOT", "0"}});
      for (const char* dir : {"0", "1"}) {
        h.pipe("basis", 0, {{"DOWN", dir}});
        h.pipe("downphi", 0, {{"MASK", std::to_string(h.maskMode())}, {"DOWN", dir}});
      }
    }
    ready = true;
    if (depth) {
      dirty = true;
      auto enc = fine().device.CreateCommandEncoder();
      show(enc, nullptr);
      auto cmd = enc.Finish();
      fine().queue.Submit(1, &cmd);
    }
  }

  void show(const wgpu::CommandEncoder& enc, const PassTimestamps& ts) {
    if (!dirty) return;
    for (size_t i = depth; i > 0; --i) fields[i - 1].correctFrom(fields[i], enc, ts, false);
    dirty = false;
  }

  // Restriction saves an anchor only on entry. Any number of display
  // passes may read it before the next relaxation on the finer grid.
  void step(const wgpu::CommandEncoder& enc, const PassTimestamps& ts) {
    if (!ready) throw std::logic_error("topopt::Solver: update before initialization");
    const size_t wanted = target();
    while (depth < wanted) {
      fields[depth].restrictTo(fields[depth + 1], enc, ts);
      ++depth;
    }
    while (depth > wanted) {
      fields[depth - 1].correctFrom(fields[depth], enc, ts, true);
      --depth;
    }
    current().relax(enc, ts);
    lastLevel = depth;
    ++iter;
    if (depth > target()) {
      fields[depth - 1].correctFrom(fields[depth], enc, ts, true);
      --depth;
    }
    dirty = depth != 0;
    if (!fine().o.deferShow) show(enc, ts);
  }
};

Solver::Solver(const wgpu::Device& device, Grid grid, const SolverParams& params) : d_(std::make_unique<Impl>()) {
  if (!grid.nx || !grid.ny || !grid.nz) throw std::invalid_argument("topopt::Solver: empty grid");
  if ((grid.nx | grid.ny | grid.nz) & 3u) throw std::invalid_argument("topopt::Solver: grid sizes must be multiples of 4");
  d_->buildLevels(grid, params);
  d_->fields.reserve(3);
  d_->ensureFields(device, params);
}

Solver::~Solver() = default;
Solver::Solver(Solver&&) noexcept = default;
Solver& Solver::operator=(Solver&&) noexcept = default;

Grid Solver::grid() const { return d_->fine().g; }
Grid Solver::activeGrid() const { return d_->fields[d_->lastLevel].g; }
const SolverParams& Solver::params() const { return d_->fine().o; }

void Solver::setParams(const SolverParams& p) {
  auto& old = d_->fine().o;
  if (p.nu != old.nu || p.e0 != old.e0 || p.f16Krylov != old.f16Krylov)
    throw std::invalid_argument("topopt::Solver: nu, e0 and f16Krylov are fixed at construction");
  d_->ensureFields(d_->fine().device, p);
  for (size_t i = 0; i < d_->fields.size(); ++i) {
    auto& f = d_->fields[i];
    const auto params = d_->parameters(p, i);
    const bool padChanged = f.o.loadPad != params.loadPad || f.o.surfacePad != params.surfacePad;
    const bool widthChanged = f.o.coarseVoidStrip != params.coarseVoidStrip;
    if (f.o.followLoad != params.followLoad) f.previous = f.loadProfile();
    f.o = params;
    f.passes.reset();
    f.variants.clear();
    f.ops.clear();
    if (widthChanged && i && f.useRegions) {
      f.writeRegionUniforms(false);
      f.controlsPending = f.initialized;
    }
    if (padChanged && f.patch && !f.useRibbonLoad) {
      f.patchCurrent = false;
      f.setLoad(f.load);
      f.controlsPending = f.initialized;
    }
  }
}

void Solver::setScene(std::span<const Support> supports) {
  d_->fine().setScene(supports);
  d_->haveScene = true;
}

void Solver::setLoad(const Load& load) {
  bool moved = false;
  for (auto& f : d_->fields) moved |= f.setLoad(load);
  if (moved) d_->moved();
}

void Solver::setPrimitives(std::span<const Primitive> primitives, const RegionOptions& options) {
  for (auto& f : d_->fields) f.setPrimitives(primitives, options);
  d_->moved();
}

void Solver::clearRegions() {
  for (auto& f : d_->fields) f.clearRegions();
}

void Solver::encodeControls(const wgpu::CommandEncoder& enc, const PassTimestamps& ts) {
  if (!ready()) return;
  auto& c = d_->current();
  if (d_->depth && c.controlsPending) d_->dirty = true;
  c.controls(enc, ts);
}

void Solver::encodeShow(const wgpu::CommandEncoder& enc, const PassTimestamps& ts) { d_->show(enc, ts); }
void Solver::init() { d_->init(); }
void Solver::update() {
  auto& s = *d_;
  std::vector<float> v;
  if (!s.readback.take(v)) return;
  if (!s.ready) {
    s.finish(v);
    return;
  }
  s.stats = s.fields[s.statsLevel].statsFrom(v);
  s.stats.iteration = s.statsIter;
  s.stats.coarse = s.statsLevel != 0;
  ++s.statsSerial;
}

bool Solver::ready() const { return d_->ready; }
void Solver::encodeStep(const wgpu::CommandEncoder& enc, const PassTimestamps& ts) { d_->step(enc, ts); }
uint64_t Solver::iteration() const { return d_->iter; }
bool Solver::onCoarseGrid() const { return d_->target() != 0; }

void Solver::requestStats() {
  auto& s = *d_;
  if (!s.ready || s.readback.result) return;
  s.statsIter = s.iter;
  s.statsLevel = s.lastLevel;
  s.readback.request(s.fine().device, s.fields[s.lastLevel].S);
}

const Stats& Solver::stats() const { return d_->stats; }
uint64_t Solver::statsSerial() const { return d_->statsSerial; }
const wgpu::Buffer& Solver::phi() const { return d_->fine().phi; }
double Solver::referenceCompliance() const { return d_->fields[d_->lastLevel].Cref; }
const wgpu::Buffer& Solver::scalarSlots() const { return d_->fields[d_->lastLevel].S; }

const wgpu::Buffer& Solver::displacement() const {
  auto& f = d_->fine();
  auto enc = f.device.CreateCommandEncoder();
  Ops ops;
  for (size_t i = d_->depth; i > 0; --i) {
    auto& h = d_->fields[i - 1];
    ops.push_back(h.basis(d_->fields[i], false));
  }
  enc.ClearBuffer(f.r);  // snapshots include padding between rows
  f.compose(ops, true);
  f.encode(enc, {{"displacement", ops}});
  auto cmd = enc.Finish();
  f.queue.Submit(1, &cmd);
  return f.r;
}
uint64_t Solver::displacementFloats() const { return d_->levels[0].nVec; }
int Solver::levels() const { return int(d_->levels.size()); }
std::vector<Solver::ShaderText> Solver::shaderSources() const { return d_->kernels.sources; }
uint64_t Solver::bufferBytes() const {
  uint64_t bytes = 0;
  for (const auto& f : d_->fields) bytes += f.allocated;
  return bytes;
}

std::vector<Solver::KernelSpan> Solver::encodeStepPerKernel(const wgpu::CommandEncoder& enc,
                                                            const std::function<const wgpu::PassTimestampWrites*(size_t)>& ts) {
  std::vector<KernelSpan> spans;
  struct Profile {
    Kernels& k;
    ~Profile() { k.trace = nullptr; k.timestamp = nullptr; }
  } profile{d_->kernels};
  profile.k.timestamp = ts;
  profile.k.trace = &spans;
  d_->step(enc, nullptr);
  return spans;
}

}  // namespace topopt
