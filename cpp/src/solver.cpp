// Coupled geometric multigrid. The active design level can change between
// updates. Each level keeps its state and its design. Corrections are
// expressed relative to a restriction, so revisiting a level preserves detail.
//
// A full approximation scheme (FAS) cycle solves the coupled equilibrium
// and design equations. Descent transfers both defects. On ascent the
// old and corrected displacement give a secant of compliance, which
// updates the same material increment. See the mixed work in bjac.wgsl.
#include "topopt/solver.h"

#include "gpu_util.h"
#include "wgsl.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <map>
#include <optional>
#include <stdexcept>
#include <unordered_map>

namespace topopt {

namespace {

using Totals = SolverDiagnostics::Totals;
static_assert(sizeof(Totals) == 32 && sizeof(SolverDiagnostics) == 64);

const double SIGMA = 1.4142135623730951 / 6;  // Modica-Mortola surface tension of the double well

using Word = uint32_t;
using Words = std::vector<Word>;
Word F(double x) { return std::bit_cast<Word>(float(x)); }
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
  uint64_t nn = 0;
  uint32_t maskStride = 0;
  uint64_t maskWords = 0;
  // At each non-root node, displacement and phase,
  // each paired with its defect. See the component planes in inc/grid.
  wgpu::Buffer MASK, system;
  wgpu::Buffer correction, scratch;  // only the leaf needs a second vector
  wgpu::TextureView delta;
};

struct Box {
  uint32_t x0, x1, y0, y1, z0, z1;
  float bottom, top;  // coverage of the first and last layers of a surface pad
  bool operator==(const Box&) const = default;
};

uint32_t ceilDiv(uint64_t a, uint64_t b) { return uint32_t((a + b - 1) / b); }

// The largest eigenvalue of the unit cube with a 3x3 block Jacobi
// preconditioner is attained by dilation or trace-free extension.
// Bounding each cell bounds their assembly by the Rayleigh quotient.
double blockRadius(double nu) {
  return std::max(18 * (1 + nu) / (11 - 12 * nu), 36 * (1 - 2 * nu) / (13 - 24 * nu));
}

// The initial solve and live statistics share one staging buffer. A restart can discard a pending map. Its callback
// holds no references into the solver.
struct Readback {
  static constexpr uint64_t bytes = sizeof(Totals);
  wgpu::Buffer rb;
  bool pending = false;

  void request(const wgpu::Device& device, const wgpu::Buffer& src) {
    if (!rb) rb = gpu::buffer(device, bytes, wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst, "topopt.readback");
    auto enc = device.CreateCommandEncoder();
    enc.CopyBufferToBuffer(src, 0, rb, 0, bytes);
    auto cb = enc.Finish();
    device.GetQueue().Submit(1, &cb);
    pending = true;
    rb.MapAsync(wgpu::MapMode::Read, 0, bytes, wgpu::CallbackMode::AllowSpontaneous,
                [](wgpu::MapAsyncStatus, wgpu::StringView) {});
  }

  bool take(Totals& out) {
    if (!pending || rb.GetMapState() == wgpu::BufferMapState::Pending) return false;
    pending = false;
    if (rb.GetMapState() != wgpu::BufferMapState::Mapped) throw std::runtime_error("topopt::Solver: scalar readback failed");
    const void* p = rb.GetConstMappedRange(0, bytes);
    if (!p) throw std::runtime_error("topopt::Solver: missing map");
    std::memcpy(&out, p, bytes);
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

// A cycle can start at any of these levels. Fields hold the persistent
// iterate and controls. The suffix of levels and the workspace are shared.
struct Field {
  Kernels& kernels;
  explicit Field(Kernels& k) : kernels(k) {}

  wgpu::Device device;
  wgpu::Queue queue;
  Grid g;
  SolverParams o;
  uint64_t N = 0;
  std::span<Level> levels;
  double radius = 1;

  uint64_t allocated = 0;
  // V is the local displacement. The smooth component
  // lives in low and is prolonged on demand, even in untouched regions.
  wgpu::Buffer V, low, phi, anchor, phiBase, scalars;
  wgpu::Buffer lag, r, snapshotV;
  wgpu::Sampler interp;
  wgpu::Buffer loadU, padU, padSave, downPadU;
  uint64_t padSaveCap = 0;

  // scene, load, pad
  Load load;
  struct Patch {
    float x0, y0, z0, fy, x1, y1, z1, planeFy;
    bool operator==(const Patch&) const = default;
  };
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

  wgpu::TextureView occupiedBricks, activeBricks;

  // pipelines, ops, programs
  std::map<std::vector<uint64_t>, Op> ops;
  struct Program { Ops state, activity, fine; };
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
  void resetMotion(float relaxation) {
    const float motion[] = {0, relaxation};
    queue.WriteBuffer(scalars, offsetof(SolverDiagnostics, inertia), motion, sizeof motion);
  }

  bool useLoadPad() const { return o.loadPad > 0; }
  wgsl::Defines defines() const {
    wgsl::Defines d;
    d.set("PACK_WORK", o.packedVectors);
    d.set("SHIFT_N", (g.nx << levels.front().l) + 1);
    d.setFloat("ADD_OMEGA", .8 / radius);
    // elasticity constants of the modal element matrix
    const double nu = o.nu, lam = nu / ((1 + nu) * (1 - 2 * nu)), mu = 1 / (2 * (1 + nu));
    d.setFloat("K_LAM", lam / 16).setFloat("K_MU", mu / 16);
    d.setFloat("D0_BLK", (lam + 4 * mu) / 9).setFloat("C0_BLK", (lam + mu) / 12);
    return d;
  }

  // Grid sizes and changeable parameters are uniforms. All levels
  // share the pipelines, including during a change of depth.
  static std::string label(const std::string& family, const Flags& flags) {
    std::string key = family;
    for (const auto& [k, v] : flags) key += std::string(" ") + k + "=" + v;
    return key;
  }

  wgpu::ComputePipeline pipe(const std::string& family, const Flags& flags = {}) {
    auto key = label(family, flags);
    auto& pipeline = kernels.pipes[key];
    if (!pipeline) {
      auto d = defines();
      for (const auto& [k, v] : flags) d.set(k, v);
      auto source = wgsl::source("solver/" + family + ".wgsl", d);
      pipeline = gpu::computePipeline(device, source, family.c_str());
      kernels.sources.push_back({key, std::move(source)});
    }
    return pipeline;
  }

  // Cache complete dispatches. Moving controls changes buffer contents
  // but usually leaves every binding and the dispatch dimensions intact.
  Op op3D(const std::string& family, uint32_t level, const Flags& flags, Words words, Binds binds,
          uint32_t gx, uint32_t gy, uint32_t gz) {
    auto pipeline = pipe(family, flags);
    auto id = [](const auto& h) { return reinterpret_cast<uintptr_t>(h.Get()); };
    std::vector<uint64_t> key{id(pipeline), gx, gy, gz, words.size()};
    key.insert(key.end(), words.begin(), words.end());
    uint64_t bytes = 0;
    for (const auto& [i, b] : binds) {
      const auto& e = b.e;
      key.insert(key.end(), {i, id(e.buffer), id(e.textureView), id(e.sampler), e.offset, e.size});
      if (e.buffer) bytes += e.size == WGPU_WHOLE_SIZE ? e.buffer.GetSize() : e.size;
    }
    auto& op = ops[std::move(key)];
    if (op.pipeline) return op;
    if (!words.empty()) {
      words.resize(4 * ceilDiv(words.size(), 4));
      auto uniformData = uniform(words.size() * 4);
      queue.WriteBuffer(uniformData, 0, words.data(), words.size() * 4);
      binds.emplace_back(0, uniformData);
    }
    op = {pipeline, gpu::bindGroupAt(device, pipeline, std::move(binds)), gx, gy, gz,
          label(family, flags) + " @L" + std::to_string(level), bytes};
    return op;
  }

  void encode(const wgpu::CommandEncoder& enc, std::initializer_list<Phase> phases, const PassTimestamps& ts = nullptr) const {
    for (const Phase& ph : phases) {
      if (ph.ops.empty()) continue;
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
  uint64_t vectorBytes(const Level& lv) const { return lv.nn * (o.packedVectors ? 8 : 12); }
  void workspace() {
    constexpr uint64_t Fb = sizeof(float);
    Level& lv0 = levels[0];
    const size_t L = levels.size() - 1;
    r = buf(vectorBytes(lv0));

    radius = blockRadius(o.nu);
    for (size_t l = 0; l <= L; l++) {
      Level& lv = levels[l];
      lv.MASK = buf(lv.maskWords * 4);
      if (l) {
        lv.delta = volume(lv.nex, lv.ney, lv.nez, wgpu::TextureFormat::RGBA16Float);
        lv.system = buf(lv.nn * 8 * Fb);
        // The first correction lives in low. Its unused workspace
        // holds one scalar per cell across changes of active grid.
        lv.correction = buf(l == 1 ? lv.nn * Fb : vectorBytes(lv));
        if (l == L) lv.scratch = buf(vectorBytes(lv));
      }
    }

    auto [x, y, z] = groups(0);
    // Per-cell lagged stress and Laplacian, then two vec4 partial
    // sums per group. Each root starts at a multiple of 64 cells.
    lag = buf(uint64_t(lv0.nex) * lv0.ney * lv0.nez * 4 + uint64_t(x) * y * z * 32);
  }
  void allocate(const Field* fine) {
    const Level& lv = levels.front();
    g = {lv.nex, lv.ney, lv.nez};
    N = g.cells();
    low = buf(levels[1].nn * 16);
    V = buf(vectorBytes(lv));
    phi = buf(N * 4);
    wgpu::SamplerDescriptor sd;
    sd.magFilter = sd.minFilter = wgpu::FilterMode::Linear;
    interp = device.CreateSampler(&sd);
    // While this field is the root, the parent's saved detail lives in
    // lv.system and its restricted phase in lv.correction. Both buffers are
    // idle in that cycle. Eight planes per child node cover all fine cells.
    // A direct edit reuses the same scratch for the warped design.
    anchor = levels[1].system;
    if (fine) {
      phiBase = lv.correction;
      r = fine->r;
      lag = fine->lag;
      radius = fine->radius;
    }
    loadU = uniform(sizeof(Patch));
    padU = uniform(sizeof(Box));
    downPadU = uniform(sizeof(Box));
    scalars = buf(sizeof(SolverDiagnostics), wgpu::BufferUsage::Uniform);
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

  bool updatePatch(const Load& ld) {
    load = ld;
    // The node weights on each axis sum to length + one. A point
    // force is the limiting case, with linear weights in all three axes.
    auto axis = [&](double c, double w, uint32_t n) {
      w = std::max(0., w);
      auto bound = [&](double x) {
        return float(std::clamp(useLoadPad() && !ld.planeF ? std::round(x) : x, 0., double(n)));
      };
      return std::pair{bound(c * n - w / 2), bound(c * n + w / 2)};
    };
    const auto [x0, x1] = axis(ld.cx, ld.w * g.nx, g.nx);
    const auto [z0, z1] = axis(ld.cz, ld.wz >= 0 ? ld.wz * g.nz : ld.w * g.nx, g.nz);
    double y = std::clamp(ld.cy * g.ny, 0., double(g.ny));
    if (useLoadPad() && !o.surfacePad) y = std::round(y);
    const float fy = float(-ld.F / ((x1 - x0 + 1) * (z1 - z0 + 1)));
    const float planeFy = float(-ld.planeF / ((g.nx + 1) * (g.nz + 1)));
    const Patch next{x0, float(y), z0, fy, x1, float(y), z1, planeFy};
    if (patch == next) return false;
    queue.WriteBuffer(loadU, 0, &next, sizeof next);
    patch = next;
    if (useLoadPad()) updateLoadPad();
    else padBox.reset();
    controlsPending = initialized;  // a bare force edit also invalidates the local model
    return true;
  }

  void updateLoadPad() {
    const int64_t pad = o.loadPad;
    const int64_t nelx = g.nx, nely = g.ny, nelz = g.nz, iy = int64_t(patch->y0);
    // The pad spans the loaded area, including any distributed deck load.
    const int64_t x0 = load.planeF ? 0 : std::min(int64_t(patch->x0), nelx - 1);
    const int64_t x1 = load.planeF ? nelx - 1 : std::clamp(int64_t(patch->x1) - 1, x0, nelx - 1);
    const int64_t z0 = load.planeF ? 0 : std::min(int64_t(patch->z0), nelz - 1);
    const int64_t z1 = load.planeF ? nelz - 1 : std::clamp(int64_t(patch->z1) - 1, z0, nelz - 1);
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
    if (next == padPrev) return;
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
      return op3D("padmove", 0, {{"MODE", mode}, {"MASK", "1"}}, params(0), {{1, phi}, {2, saved}, {8, box}}, wx, wy, 1);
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
      regU = uniform(32 + Solver::kMaxPrimitives * 48);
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

  // Pack the primitives and a 64-bit mask of the non-ribbon entries.
  void writeRegionUniforms() {
    const std::vector<Primitive>& prims = lastPrims;
    const double h = 1.0 / g.ny;
    const size_t count = prims.size();
    std::array<Word, 8 + Solver::kMaxPrimitives * 12> u{};
    auto putF = [&](size_t word, double v) { u[word] = F(v); };
    const Level& lv0 = levels[0];
    for (size_t k = 0; k < count; k++) {
      const Primitive& pr = prims[k];
      const size_t off = 8 + k * 12;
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
      const double hrCells = ribbon && pr.headroom > 0 ? std::clamp(std::round(pr.headroom / h), 0., 65535.) : 0;
      const double hrFracU = ribbon && width > 0 ? std::clamp(std::round(width * 1000), 1., 65535.) : 0;
      const uint32_t extra = hrCells > 0 ? ((uint32_t(hrFracU) << 16) | uint32_t(hrCells)) : 0;
      u[off + 8] = uint32_t(pr.kind); u[off + 9] = uint32_t(pr.role); u[off + 10] = pr.flags; u[off + 11] = extra;
    }
    u[0] = g.nx; u[1] = g.ny; u[2] = g.nz; u[3] = uint32_t(count);
    putF(4, h); putF(5, lastTotalF);
    queue.WriteBuffer(regU, 0, u.data(), (8 + count * 12) * 4);
  }
  // During an edit, preserve the design under the old mask. After a
  // warp or a grid change we already have the free design everywhere.
  enum RegionPass : Word { Edit, Initialize, Impose };
  Op opRegionUpdate(RegionPass mode) {
    return op3D("regupd", 0, {}, {mode}, {{1, phi}, {2, phiSave}, {3, regMask}, {4, regU}},
                ceilDiv(g.nx, 32), 1, ceilDiv(g.nz, 4));
  }
  // The continuous top elevation per loaded column and the force per unit weight.
  void ribbonLoad(Ops& out) {
    const Level& lv0 = levels[0];
    const uint32_t gx = ceilDiv(lv0.nnx, 16), gz = ceilDiv(lv0.nnz, 16);
    out.push_back(op3D("loadmap", 0, {}, {}, {{1, lv0.MASK}, {2, loadTexView}, {3, r}, {4, regU}}, gx, gz, 1));
    out.push_back(op3D("sum", 0, {}, {gx * gz, 1}, {{1, r}, {2, scalars}}, 1, 1, 1));
  }
  void setPrimitives(std::span<const Primitive> prims, const RegionOptions& ro) {
    if (prims.size() > Solver::kMaxPrimitives) throw std::invalid_argument("topopt::Solver: too many primitives");
    ensureRegionBuffers(ro.ribbonLoad);
    if (!useRegions || useRibbonLoad != ro.ribbonLoad) passes.reset();
    useRegions = true;
    useRibbonLoad = ro.ribbonLoad;
    lastPrims.assign(prims.begin(), prims.end());
    lastTotalF = ro.totalF;
    writeRegionUniforms();
    if (!initialized) return;  // init() evaluates the regions
    controlsPending = true;
  }
  void clearRegions() {
    if (!useRegions && !useRibbonLoad) return;
    // An empty mask restores the previous free design.
    useRegions = useRibbonLoad = false;
    lastPrims.clear();
    writeRegionUniforms();
    controlsPending = initialized;
    passes.reset();
  }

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
    }
    // Compare strain over four cells to the curvature at zero phase.
    const double well = o.volPenalty / double(N) + o.gamma / (SIGMA * g.ny * g.ny * o.eps);
    const double onset = 16 * Cref * well / std::max(o.e0 - o.emin, 1.e-30);
    auto words = gridWords(h);
    words.insert(words.end(), {F(o.sparsePhiTol), F(onset)});
    Binds b{{1, phi}, {2, occupiedBricks}, {3, V}, {4, low}, {5, scalars}};
    if (!useRibbonLoad) b.emplace_back(9, loadU);
    Ops out;
    out.push_back(op3D("brickscan", 0, {{"PATCH", b01(!useRibbonLoad)}}, words, b, wx, by, bz));
    out.push_back(op3D("brickdil", 0, {}, {uint32_t(std::clamp(o.sparseRings, 1, 31))}, {{1, occupiedBricks}, {2, activeBricks}},
                       ceilDiv(wx, 4), ceilDiv(by, 4), ceilDiv(bz, 4)));
    return out;
  }
  Op fill(const wgpu::Buffer& Y, uint64_t words, Word value = 0, uint32_t byteOffset = 0) {
    const auto groups = std::max(1u, ceilDiv(words, 256));
    const auto width = std::min(groups, 32768u);
    return op3D("setu", 0, {}, {uint32_t(words), value, byteOffset / 4}, {{1, Y}}, width, ceilDiv(groups, width), 1);
  }
  // Shared by all the operators of a cycle (inc/grid.wgsl).
  Words gridWords(const Level& a) const {
    return {a.nex, a.ney, a.nez, a.nnx, a.nny, a.nnz};
  }
  Words params(size_t l, double omega = 0) const {
    const auto& a = levels[l];
    auto data = gridWords(a);
    const bool design = Cref > 0 && l + 1 < levels.size();
    data.insert(data.end(), {a.nex / 2 + 1, a.ney / 2 + 1, a.nez / 2 + 1, 1u << l,
        F(o.emin), F(o.e0), F(o.volPenalty / N), F(o.gamma / (SIGMA * g.ny * g.ny)),
        F(o.eps), F(o.moveLimit), F(o.softMoveLimit), F(design ? std::max(o.designStep, 0.) : 0.),
        F(Cref > 0 ? 1 / Cref : 0), F(omega)});
    return data;
  }

  // Descend through the same levels whichever root is active.
  // The 32 x 8 workgroup in resrest injects 15 x 3 x 4 nodes.
  std::array<uint32_t, 3> groups(size_t l) const {
    const auto& a = levels[l + 1];
    return {ceilDiv(a.nnx, 15), ceilDiv(a.nny, 3), ceilDiv(a.nnz, 4)};
  }
  Op descend(size_t l) {
    const auto& a = levels[l];
    const auto& child = levels[l + 1];
    Binds b{{4, a.MASK}, {6, child.system}, {16, scalars}};
    Flags f;
    if (l == 0) {
      b.insert(b.end(), {{1, V}, {2, r}, {3, phi}, {5, lag}, {12, low}});
      f = {{"TOP", "1"}, {"MASK", std::to_string(maskMode())}};
      bindMask(b);
      if (useRibbonLoad) {
        f.emplace_back("RIBBON", "1");
        b.emplace_back(10, loadTexView);
      } else {
        b.emplace_back(9, loadU);
      }
      if (o.sparse) {
        f.emplace_back("SPARSE", "1");
        b.emplace_back(13, activeBricks);
      }
    } else {
      b.emplace_back(2, a.system);
    }
    auto [x, y, z] = groups(l);
    return op3D("resrest", l, f, params(l), b, x, y, z);
  }

  Op smooth(size_t l, const wgpu::Buffer& from, const wgpu::Buffer& to, double weight) {
    const auto& a = levels[l];
    const bool leaf = l + 1 == levels.size();
    Binds b{{3, a.system}, {4, a.MASK}, {8, scalars}};
    if (l > 1) b.emplace_back(5, to);
    Flags f;
    if (leaf) {
      if (from) b.emplace_back(1, from);
      else f.emplace_back("ZERO", "1");
    } else {
      f.emplace_back("PROLONG", "1");
      b.emplace_back(6, levels[l + 1].correction);
      b.emplace_back(7, a.delta);
      if (l == 1) {
        f.emplace_back("INERTIA", "1");
        b.emplace_back(11, low);
      }
      if (l + 2 < levels.size()) {
        f.emplace_back("INHERIT", "1");
        b.emplace_back(9, levels[l + 1].delta);
        b.emplace_back(10, interp);
      }
    }
    return op3D("bjac", l, f, params(l, weight / radius), b, ceilDiv(a.nnx, 31), ceilDiv(a.nny, 7), ceilDiv(a.nnz, 8));
  }

  Op relaxTop(bool state) {
    Flags f{{"MASK", std::to_string(maskMode())}};
    Binds b{{1, lag}, {3, levels[1].delta}, {4, scalars}, {5, phi}, {9, interp}};
    bindMask(b);
    if (state) {
      f.emplace_back("STATE", "1");
      b.insert(b.end(), {{2, r}, {6, V}});
    }
    if (o.sparse) {
      f.emplace_back("SPARSE", "1");
      b.emplace_back(13, activeBricks);
    }
    const auto& a = levels.front();
    return op3D("relax", 0, f, params(0), b, ceilDiv(a.nnx, 32), ceilDiv(a.nny, 4), ceilDiv(a.nnz, 4));
  }

  void cycle(Ops& out) {
    const size_t last = levels.size() - 1;
    // Assemble both defects and normalize the returned displacement.
    out.push_back(descend(0));
    auto [x, y, z] = groups(0);
    const uint32_t count = x * y * z;
    out.push_back(op3D("sum", 0, {}, {count, 0, F(o.volPenalty / N)},
                       {{1, gpu::Res(lag, 4 * N, count * 32)}, {2, scalars}}, 1, 1, 1));
    for (size_t l = 1; l < last; ++l) out.push_back(descend(l));

    // The final grid has only a displacement defect. Evaluate the
    // Chebyshev smoother in decreasing order of its roots.
    const auto& leaf = levels.back();
    constexpr int degree = 6;
    wgpu::Buffer prev;
    for (int j = degree; j > 0; --j) {
      const double t = std::sin(3.141592653589793 * j / (2 * degree + 1));
      const auto& next = j % 2 ? leaf.correction : leaf.scratch;
      out.push_back(smooth(last, prev, next, 1 / (t * t)));
      prev = next;
    }
    for (size_t l = last - 1; l > 0; --l) {
      out.push_back(smooth(l, nullptr, levels[l].correction, 1.6));
    }
    out.push_back(relaxTop(true));
  }

  // cells that the design step must not move: 0 none, 1 the load pad (a box in a uniform), 2 the region mask
  int maskMode() const { return useRegions ? 2 : (useLoadPad() ? 1 : 0); }
  void bindMask(Binds& binds) const {
    if (useRegions) binds.emplace_back(8, regMask);
    else if (useLoadPad()) binds.emplace_back(8, padU);
  }

  const Program& program() {
    if (passes) return *passes;
    Program p;
    if (o.sparse) p.activity = activityOps();
    cycle(p.state);
    if (o.designStep > 0 && o.stateEvery > 1) p.fine.push_back(relaxTop(false));
    return passes.emplace(std::move(p));
  }

  void prepare(double ref) {
    initialized = true;
    Cref = ref;
    local = 0;
    passes.reset();
    program();
    previous = loadProfile();
    if (useLoadPad()) pipe("padmove", {{"MODE", "restore"}, {"MASK", "1"}});
    if (o.followLoad) {
      pipe("follow", {{"REGIONS", "0"}});
      if (useRegions) pipe("follow", {{"REGIONS", "1"}});
    }
  }

  void imposeControls(const wgpu::CommandEncoder& enc, const PassTimestamps& ts, Ops& ops, const char* name) {
    controlsPending = false;
    padPrev.reset();
    appliedMask = maskMode();
    if (!useRegions && regMask) enc.ClearBuffer(regMask);
    if (useRegions) {
      ops.push_back(opRegionUpdate(initialized ? Impose : Initialize));
    } else if (useLoadPad()) {
      // The initial pad is backed by void. Later restrictions save the free material.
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
    Binds binds{{1, src.phi}, {2, down ? gpu::Res(c.phi) : gpu::Res(levels[1].delta)}, {4, c.phiBase}};
    if (down) binds.emplace_back(5, anchor);
    if (mode == 2) {
      if (down) binds.emplace_back(3, src.phiSave);
      binds.emplace_back(8, src.regMask);
    }
    if (mode == 1) {
      if (down) {
        queue.WriteBuffer(src.downPadU, 0, &*src.padPrev, sizeof(Box));
        binds.emplace_back(3, src.padSave);
      }
      binds.emplace_back(8, down ? src.downPadU : src.padU);
    }
    return op3D("downphi", 0, {{"MASK", std::to_string(mode)}, {"DOWN", b01(down)}},
                {src.g.nx, src.g.ny, src.g.nz}, binds,
                ceilDiv(c.g.nx, 64), ceilDiv(c.g.ny, 4), c.g.nz);
  }

  // Hierarchical basis: u = scale * (V + P low). Only the
  // coincident nodes are needed for a change of optimization depth.
  Op basis(Field& c, bool down) {
    const auto &f = levels[0], &h = levels[1];
    Binds b{{1, V}, {2, c.V}, {3, low}, {4, h.MASK}, {5, scalars}};
    if (!down) {
      b.emplace_back(6, c.scalars);
      b.emplace_back(7, c.low);
    }
    return op3D("basis", 0, {{"DOWN", b01(down)}},
                {h.nnx, h.nny, f.nnx, f.nny},
                b, ceilDiv(h.nnx, 32), ceilDiv(h.nny, 4), h.nnz);
  }

  Op snapshot() {
    const auto& h = levels[0];
    return op3D("compose", 0, {}, params(0), {{1, V}, {2, h.MASK}, {3, snapshotV}, {4, scalars}, {12, low}},
                ceilDiv(h.nnx, 32), ceilDiv(h.nny, 4), h.nnz);
  }

  // A level change or an edit invalidates the
  // previous correction, which may now belong to a different root.
  void refresh(Ops& out) {
    local = 0;
    out.push_back(fill(scalars, 1, F(0), offsetof(SolverDiagnostics, inertia)));
    if (useRibbonLoad) ribbonLoad(out);
  }

  void restrictTo(Field& c, const wgpu::CommandEncoder& enc, const PassTimestamps& ts) {
    Ops ops{freeOp(true, c), basis(c, true), fill(c.scalars, 1, F(1), offsetof(SolverDiagnostics, scale))};
    // The injected coefficients overwrite c.V. Discard the old
    // background, including corrections left by diagnostic snapshots.
    ops.push_back(fill(c.low, c.low.GetSize() / 4));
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
    Ops ops{freeOp(false, c), op3D("upphi", 0, {}, params(0), {{1, levels[1].delta}, {2, phi}, {3, anchor}, {4, interp}},
                                    ceilDiv(g.nx, 64), ceilDiv(g.ny, 4), g.nz / 4)};
    imposeControls(enc, ts, ops, "correct");
    if (resume) {
      ops.push_back(basis(c, false));
      refresh(ops);
      // The last fine-grid step size belongs to the previous pose.
      ops.push_back(fill(scalars, 1, F(.15), offsetof(SolverDiagnostics, relaxation)));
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
      // Moving a load across a slab leaves the slab itself in place.
      const float z = useLoadPad() ? 0 : float(load.cz * g.nz);
      const float x = useLoadPad() ? 0 : float(load.cx * g.nx);
      std::fill(p.begin(), p.end(), std::array<float, 3>{y, z, x});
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
      // Anchor the move at the supports. A linear shear preserves straight
      // members. For decks the shader tapers by height instead of span.
      std::vector<std::array<float, 4>> shift(now.size());
      const float start = std::max(1.f, float((load.cx - load.w / 2) * g.nx));
      for (uint32_t x = 0; x <= g.nx; x++) {
        const float w = floor ? 1.f : std::min(1.f, x / start);
        const float dx = previous[x][2] - now[x][2];
        const float dy = previous[x][0] - now[x][0];
        const float dz = previous[x][1] - now[x][1];
        shift[x] = {dx * w, dy * w, dz * w, now[x][0]};
      }
      const auto bytes = shift.size() * sizeof(shift[0]);
      if (!motion) motion = uniform(((g.nx << levels.front().l) + 1) * 16ull);
      queue.WriteBuffer(motion, 0, shift.data(), bytes);
      const auto& h = levels[0];
      const bool masked = appliedMask == 2 && !bare;
      Binds b{{1, phi}, {2, V}, {3, motion}, {6, anchor}, {7, r}, {8, h.MASK}, {9, low}};
      if (masked) {
        b.emplace_back(4, regMask);
        b.emplace_back(5, phiSave);
      }
      result.push_back(op3D("follow", 0, {{"REGIONS", b01(masked)}},
                            {g.nx, g.ny, g.nz, uint32_t(floor)},
                            b, ceilDiv(h.nnx, 32), ceilDiv(h.nny, 4), h.nnz));
      encode(enc, {{name, result}}, ts);
      result.clear();
      enc.ClearBuffer(low);
      enc.CopyBufferToBuffer(r, 0, V, 0, V.GetSize());
      enc.CopyBufferToBuffer(anchor, 0, phi, 0, N * 4);
    }
    previous = std::move(now);
    return moved;
  }

  // Bare patches only change loadU. A warp or new mask needs updated material.
  void controls(const wgpu::CommandEncoder& enc, const PassTimestamps& ts) {
    Ops ctrl;
    bool warped = false;
    if (controlsPending) {
      Ops pad;
      if (maskMode() == 1 || appliedMask == 1) movePad(pad, ctrl);
      warped = followLoad(enc, ts, ctrl, "ctrl");
      if (useRegions || appliedMask == 2) ctrl.push_back(opRegionUpdate(warped ? Impose : Edit));
      ctrl.insert(ctrl.end(), pad.begin(), pad.end());
      appliedMask = maskMode();
    }

    if (warped || !ctrl.empty() || !passes) {
      refresh(ctrl);
      encode(enc, {{"ctrl", ctrl}}, ts);
    }
    controlsPending = false;
    local = 0;
  }

  uint32_t local = 0;
  void relax(const wgpu::CommandEncoder& enc, const PassTimestamps& ts) {
    const auto& p = program();
    if (o.designStep > 0 && local % std::max(o.stateEvery, 1)) {
      encode(enc, {{"design", p.fine}}, ts);
    } else {
      encode(enc, {{"activity", p.activity}, {"state", p.state}}, ts);
    }
    ++local;
  }
};

Stats SolverDiagnostics::Totals::stats(double referenceCompliance, uint64_t cells) const {
  Stats st;
  st.C = (double(fu) + ru) / referenceCompliance;  // 2 f.u - u.K.u = f.u + r.u
  st.vol = volume;
  st.per = perimeter;
  st.J = st.C + st.vol + st.per;
  st.volFrac = double(mass) / cells;
  st.phiMean = double(phase) / cells;
  st.res = std::sqrt(double(rr) / (ff > 0 ? ff : 1));
  return st;
}

struct Solver::Impl {
  Kernels kernels;
  std::vector<Level> levels;
  std::vector<Field> fields;
  size_t depth = 0, lastLevel = 0;
  uint64_t iter = 0, lastMove = 0;
  double travel = 0;
  bool dirty = false;
  bool haveScene = false, ready = false;
  int initSteps = 0;
  Ops initBatch;
  Readback readback;
  Stats stats;
  uint64_t statsSerial = 0, statsIter = 0;
  size_t statsLevel = 0;

  Field& fine() { return fields.front(); }
  Field& current() { return fields[depth]; }

  void buildLevels(Grid g) {
    uint32_t nex = g.nx, ney = g.ny, nez = g.nz;
    for (uint32_t l = 0;; l++) {
      Level lv;
      lv.l = l; lv.nex = nex; lv.ney = ney; lv.nez = nez;
      lv.nnx = nex + 1; lv.nny = ney + 1; lv.nnz = nez + 1;
      lv.nn = uint64_t(lv.nnx) * lv.nny * lv.nnz;
      lv.maskStride = ceilDiv(lv.nnx, 8);
      lv.maskWords = uint64_t(lv.maskStride) * lv.nny * lv.nnz;
      levels.push_back(lv);
      // Retain at least two descents for each eligible starting grid.
      if (((nex | ney | nez) & 1u) || (l >= 4 && std::max({nex, ney, nez}) <= 4)) break;
      nex /= 2; ney /= 2; nez /= 2;
    }
  }

  // A design relaxation here always uses the local mesh width. The
  // corresponding unit-cell displacement and compliance scale by 2^l.
  static SolverParams parameters(SolverParams p, size_t l) {
    if (l) {
      p.stateEvery = 1;
      p.designStep *= 2;
      if (p.loadPad) p.loadPad = (p.loadPad + (1 << l) - 1) >> l;
    }
    return p;
  }

  // Keep every field once allocated. Parameters can enable a deeper
  // cycle later, without rebuilding the hierarchy or losing the iterate.
  void ensureFields(const wgpu::Device& device, const SolverParams& params) {
    const size_t count = params.quarterStart ? 3 : (params.coarseStart || params.coarseOnMove ? 2 : 1);
    for (size_t l = fields.size(); l < count && l + 1 < levels.size(); ++l) {
      const auto& lv = levels[l];
      if ((lv.nex | lv.ney | lv.nez) & 3u) break;
      auto& s = fields.emplace_back(kernels);
      s.device = device;
      s.queue = device.GetQueue();
      s.levels = std::span(levels).subspan(l);
      s.o = parameters(params, l);
      if (!l) s.workspace();
      s.allocate(l ? &fine() : nullptr);
      if (l) {
        const auto& f = fine();
        if (f.patch) s.updatePatch(f.load);
        if (f.useRegions) s.setPrimitives(f.lastPrims, {f.useRibbonLoad, f.lastTotalF});
        if (ready) s.prepare(std::ldexp(f.Cref, int(l)));
      }
    }
  }

  size_t target() const {
    const auto& o = fields.front().o;
    const uint64_t age = iter - lastMove;
    const double limit = travel ? std::min<double>(o.coarseOnMove, 2 + 4 * travel) : o.coarseStart;
    if (double(age) >= limit) return 0;
    const bool quarter = !travel && age < uint64_t(std::max(0, o.quarterStart));
    return std::min<size_t>(fields.size() - 1, quarter ? 2 : 1);
  }

  void moved(double distance) {
    if (!ready) return;
    // Measure pointer travel in cells on the original grid. A new
    // mask or force magnitude may change without a translation.
    const auto& f = fine();
    const float cells = distance > 0 ? float(distance) : float(std::max(4, f.o.coarseOnMove));
    // A handle can move both a prescribed region and its load. Within
    // one update keep the larger excursion, and decay only once.
    if (iter == lastMove && travel >= cells) return;
    travel = (depth && iter != lastMove ? 0.875 * travel : 0) + cells;
    lastMove = iter;
    fields[target()].resetMotion(std::min(0.35f, float(travel / 64)));
  }

  void submitInit(Ops first = {}) {
    auto& s = current();
    auto enc = s.device.CreateCommandEncoder();
    if (!first.empty()) s.encode(enc, {{"init", first}});
    s.encode(enc, {{"solve", initBatch}});
    auto cmd = enc.Finish();
    s.queue.Submit(1, &cmd);
    readback.request(s.device, s.scalars);
    initSteps += 4;
  }

  void init() {
    ready = false;
    if (readback.pending) readback = {};
    stats = {};
    statsSerial = 0;
    iter = lastMove = depth = lastLevel = 0;
    travel = 0;
    dirty = false;
    lastLevel = depth = target();
    auto& s = current();
    if (!haveScene || !(s.patch || s.useRibbonLoad)) throw std::logic_error("topopt::Solver: missing supports or load");
    auto enc = s.device.CreateCommandEncoder();
    SolverDiagnostics initial{};
    initial.relaxation = initial.scale = 1;
    for (auto& f : fields) {
      f.initialized = false;
      f.Cref = 0;
      enc.ClearBuffer(f.V);
      enc.ClearBuffer(f.anchor);
      if (f.phiBase) enc.ClearBuffer(f.phiBase);
      f.queue.WriteBuffer(f.scalars, 0, &initial, sizeof initial);
      if (f.low) enc.ClearBuffer(f.low);
    }
    Ops init{s.fill(s.phi, s.N, F(s.o.phi0))};
    s.imposeControls(enc, {}, init, "init");
    s.encode(enc, {{"init", init}});
    auto cmd = enc.Finish();
    s.queue.Submit(1, &cmd);
    Ops first;
    s.refresh(first);

    initSteps = 0;
    initBatch.clear();
    s.passes.reset();
    const auto& steps = s.program().state;
    for (int i = 0; i < 4; ++i) initBatch.insert(initBatch.end(), steps.begin(), steps.end());
    submitInit(first);
  }

  void finish(const Totals& t) {
    if (t.rr > .001 * t.ff && initSteps < 80) {
      submitInit();
      return;
    }
    const double ref = std::ldexp(double(t.fu) + t.ru, -int(depth));
    if (!(ref > 0) || !std::isfinite(ref)) throw std::runtime_error("topopt::Solver: invalid reference compliance");
    initBatch.clear();
    for (size_t i = 0; i < fields.size(); ++i) {
      auto& f = fields[i];
      f.prepare(std::ldexp(ref, int(i)));
      if (!i) continue;
      auto& h = fields[i - 1];
      h.pipe("upphi");
      for (const char* dir : {"0", "1"}) {
        h.pipe("basis", {{"DOWN", dir}});
        h.pipe("downphi", {{"MASK", std::to_string(h.maskMode())}, {"DOWN", dir}});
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

  void resume(const wgpu::CommandEncoder& enc, const PassTimestamps& ts, size_t wanted) {
    while (depth > wanted) {
      fields[depth - 1].correctFrom(fields[depth], enc, ts, true);
      --depth;
    }
  }

  // Traverse the same grids for an edit whether paused or running.
  // When leaving a coarse grid, move its material before transferring
  // it. On entry, restrictTo moves the newly restricted material.
  void controls(const wgpu::CommandEncoder& enc, const PassTimestamps& ts) {
    const size_t wanted = target();
    auto& f = current();
    if (depth == wanted && !f.controlsPending && f.passes) return;
    if (depth >= wanted) f.controls(enc, ts);
    while (depth < wanted) {
      fields[depth].restrictTo(fields[depth + 1], enc, ts);
      ++depth;
    }
    resume(enc, ts, wanted);
    dirty = depth != 0;
  }

  void step(const wgpu::CommandEncoder& enc, const PassTimestamps& ts) {
    if (!ready) throw std::logic_error("topopt::Solver: update before initialization");
    controls(enc, ts);
    current().relax(enc, ts);
    lastLevel = depth;
    ++iter;
    resume(enc, ts, target());
    dirty = depth != 0;
    if (!fine().o.deferShow) show(enc, ts);
  }
};

Solver::Solver(const wgpu::Device& device, Grid grid, const SolverParams& params) : d_(std::make_unique<Impl>()) {
  if (!grid.nx || !grid.ny || !grid.nz) throw std::invalid_argument("topopt::Solver: empty grid");
  if ((grid.nx | grid.ny | grid.nz) & 3u) throw std::invalid_argument("topopt::Solver: grid sizes must be multiples of 4");
  d_->buildLevels(grid);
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
  if (p.nu != old.nu || p.e0 != old.e0 || p.packedVectors != old.packedVectors)
    throw std::invalid_argument("topopt::Solver: nu, e0 and packedVectors are fixed at construction");
  d_->ensureFields(d_->fine().device, p);
  for (size_t i = 0; i < d_->fields.size(); ++i) {
    auto& f = d_->fields[i];
    const auto params = d_->parameters(p, i);
    const bool padChanged = f.o.loadPad != params.loadPad || f.o.surfacePad != params.surfacePad;
    const bool widthChanged = f.o.coarseVoidStrip != params.coarseVoidStrip;
    if (f.o.followLoad != params.followLoad) f.previous = f.loadProfile();
    f.o = params;
    f.local = 0;
    f.passes.reset();
    f.ops.clear();
    if (widthChanged && i && f.useRegions) {
      f.writeRegionUniforms();
      f.controlsPending = f.initialized;
    }
    if (padChanged && f.patch) {
      f.patch.reset();
      f.updatePatch(f.load);
      f.controlsPending = f.initialized;
    }
  }
}

void Solver::setScene(std::span<const Support> supports) {
  d_->fine().setScene(supports);
  d_->haveScene = true;
}

void Solver::setLoad(const Load& load) {
  const auto& l = d_->fine().load;
  const auto g = grid();
  const double distance = std::max({g.nx * std::abs(load.cx - l.cx), g.ny * std::abs(load.cy - l.cy),
                                    g.nz * std::abs(load.cz - l.cz)});
  bool moved = false;
  for (auto& f : d_->fields) {
    if (f.useRibbonLoad) {
      f.useRibbonLoad = false;
      f.passes.reset();
      f.patch.reset();
    }
    moved |= f.updatePatch(load);
  }
  if (moved) d_->moved(distance);
}

void Solver::setPrimitives(std::span<const Primitive> primitives, const RegionOptions& options) {
  const auto& f = d_->fine();
  const auto& prev = f.lastPrims;
  if (f.useRegions && options.ribbonLoad == f.useRibbonLoad && options.totalF == f.lastTotalF &&
      std::equal(prev.begin(), prev.end(), primitives.begin(), primitives.end())) return;
  double distance = 0;
  if (prev.size() == primitives.size()) {
    for (size_t i = 0; i < prev.size(); ++i)
      for (int k = 0; k < 3; ++k)
        distance = std::max({distance, std::abs(prev[i].a[k] - primitives[i].a[k]),
                             std::abs(prev[i].b[k] - primitives[i].b[k])});
  }
  for (auto& f : d_->fields) f.setPrimitives(primitives, options);
  d_->moved(distance * grid().ny);
}

void Solver::clearRegions() {
  for (auto& f : d_->fields) f.clearRegions();
}

void Solver::encodeControls(const wgpu::CommandEncoder& enc, const PassTimestamps& ts) {
  if (!ready()) return;
  d_->controls(enc, ts);
  if (!params().deferShow) d_->show(enc, ts);
}

void Solver::encodeShow(const wgpu::CommandEncoder& enc, const PassTimestamps& ts) { d_->show(enc, ts); }
void Solver::init() { d_->init(); }
void Solver::update() {
  auto& s = *d_;
  Totals v;
  if (!s.readback.take(v)) return;
  if (!s.ready) {
    s.finish(v);
    return;
  }
  const auto& field = s.fields[s.statsLevel];
  s.stats = v.stats(field.Cref, field.N);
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
  if (!s.ready || s.readback.pending) return;
  s.statsIter = s.iter;
  s.statsLevel = s.lastLevel;
  s.readback.request(s.fine().device, s.fields[s.lastLevel].scalars);
}

const Stats& Solver::stats() const { return d_->stats; }
uint64_t Solver::statsSerial() const { return d_->statsSerial; }
const wgpu::Buffer& Solver::phi() const { return d_->fine().phi; }
double Solver::referenceCompliance() const { return d_->fields[d_->lastLevel].Cref; }
const wgpu::Buffer& Solver::diagnosticsBuffer() const { return d_->fields[d_->lastLevel].scalars; }

const wgpu::Buffer& Solver::displacement() const {
  auto& f = d_->fine();
  auto enc = f.device.CreateCommandEncoder();
  Ops ops;
  for (size_t i = d_->depth; i > 0; --i) {
    auto& h = d_->fields[i - 1];
    ops.push_back(h.basis(d_->fields[i], false));
  }
  if (!f.snapshotV) f.snapshotV = f.buf(displacementFloats() * 4);
  enc.ClearBuffer(f.snapshotV);  // snapshots include padding between rows
  ops.push_back(f.snapshot());
  f.encode(enc, {{"displacement", ops}});
  auto cmd = enc.Finish();
  f.queue.Submit(1, &cmd);
  return f.snapshotV;
}
uint64_t Solver::displacementFloats() const {
  const Grid g = grid();
  const uint64_t stride = ceilDiv(g.nx + 1, 16) * 16;
  return 3 * stride * (g.ny + 1) * (g.nz + 1);
}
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
