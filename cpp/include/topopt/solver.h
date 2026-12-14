// Realtime 3D phase-field topology optimization (minimum compliance) on a regular hex grid.
//
// Model: a phase field phi per cell with stiffness emin + (e0 - emin) * max(phi, 0)^2,
// volume cost volPenalty * mean(phi^2), a Modica-Mortola perimeter term (weight gamma, interface parameter eps in
// cells) and a nonnegative phase with no upper bound. Optional solid pad under the load patch.
// One geometric hierarchy holds displacement and design. Each update
// transfers the defects in both equations in one matrix-free Q1 cycle.
// A local complementary-energy step smooths the resulting design.
//
// The solver has no window and no event loop. It records an update into the host's command encoder:
//   topopt::Solver s(device, {256, 128, 128}, {.gamma = 0.35});
//   s.setScene(supports);
//   s.setLoad(load);
//   s.init();                                  // a few GPU round trips: call update() until ready()
//   while (!s.ready()) { instance.ProcessEvents(); s.update(); }
//   s.encodeStep(encoder);                     // one update; submit the encoder whenever you like
// init(), requestStats() and the diagnostic displacement() snapshot submit their own command buffers.
// The host keeps the WebGPU event loop going (instance.ProcessEvents() natively; the browser does it on the web).
//
// Each axis must be divisible by 4. Prefer grids with several factors of 2
// so the coarsest elasticity grid is small, e.g. 512 x 256 x 256.
// The largest buffer holds three padded planes of f32 per node. The
// device needs matching maxBufferSize / maxStorageBufferBindingSize limits for large grids.
#pragma once

#include "topopt/types.h"

#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace topopt {

struct SolverParams {
  // objective
  double volPenalty = 36;  // weight of the volume cost mean(phi^2)
  double gamma = 0.35;     // perimeter weight (relative to the domain height); smaller: finer structures
  double eps = 0.95;       // interface parameter in cells (about 2.8 cells from 10% to 90%)
  // Optional geometric warm start. Move design and displacement with
  // the load before optimization, even when paused. Use only with a
  // cantilever fixed at x=0 or a pad or ribbon supported at y=0.
  bool followLoad = false;
  int loadPad = 0;         // solid thickness in cells under the patch, or the whole plane with planeF (0: none)
  bool surfacePad = false; // pad ends at the load elevation, with the space above the plane kept clear
  // material
  double nu = 0.3;                 // Poisson ratio
  double emin = 1e-4, e0 = 1;      // stiffness of void and of solid
  double phi0 = 0.5;               // uniform start value
  // Design corrections in a coupled cycle.
  double designStep = 0.7;     // coarse step multiplier. At zero, edits can still move material.
  double moveLimit = 1;        // hard limit on each prolongated correction and local smoothing step
  double softMoveLimit = 0.15; // soft limit in the coarse predictor and corrector
  // Three signed 18-bit components share an exponent. Disable to
  // store three f32 values per nodal vector.
  bool packedVectors = true;

  // Sparse relaxation on 4^3-cell bricks covering material, the
  // load and a halo. All nodes still receive the smooth correction.
  bool sparse = false;
  int sparseRings = 1;  // halo in bricks, clamped to 1..31
  double sparsePhiTol = 0.002;
  int stateEvery = 1;  // run a coupled cycle every N fine updates, smoothing the design in between

  // Run a prefix of the updates on successively coarser meshes. A
  // control edit resets the age of the active mesh. Zero disables it.
  int coarseStart = 0;   // initial updates at half resolution or below
  int quarterStart = 0;  // of those, initial updates at quarter resolution
  int coarseOnMove = 0;  // maximum updates below full resolution after an edit
  double coarseVoidStrip = 0;  // minimum clearance beside a ribbon, coarse cells
  bool deferShow = false;  // batch several updates before encodeShow()
};

// A prescribed region in domain units (height 1). Void is phi = 0, solid is phi = 1,
// with fractional coverage on ribbons and sleeves. Later primitives override earlier
// ones. Ribbons take the role of the nearest segment.
struct Primitive {
  enum class Kind : uint32_t { Box = 1, Ribbon = 2, Capsule = 3, Sphere = 4, Sleeve = 5 };
  enum class Role : uint32_t { Free = 0, Solid = 1, Void = 2 };
  Kind kind = Kind::Box;
  Role role = Role::Solid;
  std::array<double, 3> a{}, b{};  // box: min and max corner; ribbon and capsule: the two ends; sphere: centre a
  double r = 0;                    // ribbon: half width, otherwise outer radius
  double t = 0;                    // ribbon thickness or bore radius of a Z-aligned sleeve (a.xy, a.z to b.z)
  uint32_t flags = 0;              // kLoaded: the ribbon's top surface carries the distributed load
  double headroom = 0;             // ribbon: height of the space above it that is kept void ...
  double headroomWidthFrac = 0;    // ... and its width relative to the ribbon's
  static constexpr uint32_t kLoaded = 1;
  // A single X-ordered deck. Its elevation depends on X across the entire
  // width. On slabs at least two cells thick the upper face has fractional
  // coverage, and the load is shared between neighbouring node layers.
  static constexpr uint32_t kSpan = 2;

  bool operator==(const Primitive&) const = default;
};
struct RegionOptions {
  bool ribbonLoad = true;  // the load is a total downward force spread over the top nodes of the loaded ribbons
  double totalF = 1;       // (replaces the patch load of setLoad); false: regions only, the patch load stays
};

// Objective and state diagnostics. Compliance and residual come from the
// last state step, including when several design steps share that state.
struct Stats {
  double J = 0;         // objective estimate: compliance / reference compliance + volume + perimeter
  double C = 0;         // compliance relative to the uniform start design
  double vol = 0, per = 0;
  double volFrac = 0;   // mean(phi^2)
  double phiMean = 0;   // mean(phi)
  double res = 0;       // relative residual of the state
  uint64_t iteration = 0;  // number of updates encoded when the stats were requested
  bool coarse = false;  // statistics for a coarser level
};

// Layout of diagnosticsBuffer() on the active grid. Matches Scalars in
// shaders/solver/inc/state.wgsl. Only the totals are read for live stats.
struct SolverDiagnostics {
  struct Totals {
    float ff, fu, ru, rr;  // dot products of load f, displacement u and residual r
    float volume, perimeter, mass, phase;

    Stats stats(double referenceCompliance, uint64_t cells) const;
  } totals;
  float rz, ribbon, previousScale, ray;
  float inertia, relaxation, carry, scale;
};

class Solver {
 public:
  Solver(const wgpu::Device& device, Grid grid, const SolverParams& params = {});
  ~Solver();
  Solver(Solver&&) noexcept;
  Solver& operator=(Solver&&) noexcept;

  Grid grid() const;
  const SolverParams& params() const;

  // Changes parameters between updates (everything except nu, e0 and packedVectors, which are fixed at construction).
  // Takes effect with the next encodeStep; the design is kept.
  void setParams(const SolverParams& params);

  // Supports. Call before init(); changing them later needs a new init().
  void setScene(std::span<const Support> supports);

  // Load patch. May be called between updates at any time (e.g. while dragging): the next update continues from
  // the current design. With a load pad, the pad moves along and the design under its old position is restored.
  // Ends a ribbon load set by setPrimitives.
  void setLoad(const Load& load);

  // Prescribed regions (at most kMaxPrimitives) and, with options.ribbonLoad, the distributed load on the loaded
  // ribbons. May be called between updates at any time (dragging): the regions are re-evaluated on the GPU at the
  // start of the next update, and the design that a region covered before is restored where it moved away.
  // clearRegions() goes back to no regions (and to the patch load of setLoad).
  static constexpr size_t kMaxPrimitives = 64;
  void setPrimitives(std::span<const Primitive> primitives, const RegionOptions& options = {});
  void clearRegions();

  // Start from phi0 and compute the reference compliance at the
  // opening resolution. Call update() until ready() returns true.
  void init();
  void update();
  bool ready() const;

  // Records one update (state step + design step) into `encoder`. Needs ready(). Do not call setLoad/setParams
  // between two encodeStep calls on the same encoder: their uniform writes take effect immediately.
  void encodeStep(const wgpu::CommandEncoder& encoder, const PassTimestamps& ts = nullptr);
  uint64_t iteration() const;  // updates encoded since init
  // Depth of the next update, and grid of the most recent update.
  bool onCoarseGrid() const;
  Grid activeGrid() const;
  // Apply pending edits and any grid change without advancing the iteration.
  // Use while paused. encodeStep already includes this work.
  void encodeControls(const wgpu::CommandEncoder& encoder, const PassTimestamps& ts = nullptr);
  // With deferShow, call after the frame's updates and before reading phi().
  // Applies outstanding design corrections to finer grids (passes named "correct").
  void encodeShow(const wgpu::CommandEncoder& encoder, const PassTimestamps& ts = nullptr);

  // Asks for fresh statistics (asynchronous, one request in flight at most). stats() returns the latest ones that
  // arrived; statsSerial() increases with every arrival.
  void requestStats();
  const Stats& stats() const;
  uint64_t statsSerial() const;

  // The design field: nx * ny * nz f32, x fastest, then y, then z (Storage | CopySrc | CopyDst). This is what
  // topopt::Renderer reads.
  const wgpu::Buffer& phi() const;

  // ---- for tests and tools
  double referenceCompliance() const;  // set by init
  const wgpu::Buffer& diagnosticsBuffer() const;  // one SolverDiagnostics
  // Submits an f32 snapshot of the fine displacement. This allocates
  // a buffer on first use, with three planes and rows padded to 16 floats.
  const wgpu::Buffer& displacement() const;
  uint64_t displacementFloats() const;
  int levels() const;
  // WGSL of every pipeline created so far (template name, expanded code)
  struct ShaderText { std::string name, code; };
  std::vector<ShaderText> shaderSources() const;
  // GPU memory held in buffers, bytes
  uint64_t bufferBytes() const;
  // One update like encodeStep, but with every kernel in a compute pass of its own, so that each can be timed:
  // ts(i) supplies the timestamp writes for the i-th kernel.
  struct KernelSpan { std::string phase, kernel; uint64_t boundBytes = 0; };
  std::vector<KernelSpan> encodeStepPerKernel(const wgpu::CommandEncoder& encoder,
                                              const std::function<const wgpu::PassTimestampWrites*(size_t)>& ts = nullptr);

 private:
  struct Impl;
  std::unique_ptr<Impl> d_;
};

}  // namespace topopt
