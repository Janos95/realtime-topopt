// Runs a scripted session and records, for every update, its GPU time and the optimizer's scalars: the before / after
// harness for performance work ("time to a design state").
//   topopt_solver_trace [--scene base|corners|deck|footbridge] [--n N] [--updates U] [--runs R] [--out FILE.tsv]
//                       [--drag U0:U1:CY] [--no-script] [--packed 0|1] [--k K] [--dump-phi FILE] [--png FILE]
//                       [--sparse 0|1] [--rings R] [--settle N]
//                       [--set name=value] [--freeze-at U] [--window W]
// Sessions: the footbridge runs the control part of the recorder's choreography (two spline points dragged, then the
// clearance box; 950 updates); the other scenes run 700 updates and move the load between updates 350 and 362
// (deck: down to half height; base, corners: to y = 0.3). --k K: K updates per recorded step (one encoder);
// --updates then counts steps, and the scripts advance K updates per step.
// Up to 2 * W steps (--window W, default 4) are in flight: the tool blocks only on the oldest of them, with the
// others queued behind it, so that the GPU always has work (an idling GPU lowers its clocks). The summary also
// gives the wall time of the session: it is close to the GPU time when the GPU was busy throughout.
// Per update report the minimum GPU time over repeated runs, the
// objective J = C + vol + per, and the material fraction. The summary lists J and material at fixed update counts and
// at fixed amounts of accumulated GPU time.
#include "common/footbridge_motion.h"
#include "common/native.h"
#include "common/scenes.h"
#include "solver_params.h"
#include "topopt/topopt.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

struct Args {
  std::string scene = "footbridge", out, dumpPhi, png;
  uint32_t n = 256;
  int updates = -1, runs = 1, dragFrom = -1, dragTo = -1, k = 1, settle = 0, window = 4, freezeAt = -1;
  double dragCy = 0.5;
  bool script = true;
  std::vector<std::pair<std::string, double>> sets;  // --set name=value: solver parameters by name
};

struct Row {
  double ms = 1e30, defect = 0, relaxation = 0;
  topopt::Stats stats;
};

// Each submission writes both timestamps and the exact grid's diagnostics
// into one buffer. Wait only when its slot in the ring needs to be reused.
struct Sample {
  int64_t start, end;
  topopt::SolverDiagnostics data;
};

struct Flight {
  wgpu::Buffer buffer;
  wgpu::Future mapped;
  uint64_t cells = 0;
  double reference = 0;

  explicit Flight(const app::Gpu& gpu) {
    wgpu::BufferDescriptor bd;
    bd.size = sizeof(Sample);
    bd.usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead;
    buffer = gpu.device.CreateBuffer(&bd);
  }

  void submit(const app::Gpu& gpu, const wgpu::CommandEncoder& enc, const topopt::Solver& solver, const wgpu::Buffer& timestamps) {
    cells = solver.activeGrid().cells();
    reference = solver.referenceCompliance();
    enc.CopyBufferToBuffer(timestamps, 0, buffer, 0, offsetof(Sample, data));
    enc.CopyBufferToBuffer(solver.diagnosticsBuffer(), 0, buffer, offsetof(Sample, data), sizeof(Sample::data));
    gpu.submit(enc);
    mapped = buffer.MapAsync(wgpu::MapMode::Read, 0, sizeof(Sample), wgpu::CallbackMode::WaitAnyOnly,
                             [](wgpu::MapAsyncStatus, wgpu::StringView) {});
  }

  void collect(const app::Gpu& gpu, Row& row, uint64_t fineCells) {
    if (gpu.instance.WaitAny(mapped, UINT64_MAX) != wgpu::WaitStatus::Success || buffer.GetMapState() != wgpu::BufferMapState::Mapped)
      throw std::runtime_error("readback of a step failed");
    Sample sample;
    std::memcpy(&sample, buffer.GetConstMappedRange(), sizeof sample);
    buffer.Unmap();
    const auto& d = sample.data;
    row.ms = std::min(row.ms, double(sample.end - sample.start) / 1e6);
    row.stats = d.totals.stats(reference, cells);
    row.stats.coarse = cells != fineCells;
    row.defect = d.totals.fu > 0 ? double(d.rz) / d.totals.fu : 0;
    row.relaxation = d.relaxation;
  }
};

}  // namespace

int main(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; i++) {
    const std::string k = argv[i];
    auto next = [&]() -> const char* { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", k.c_str()); std::exit(2); } return argv[++i]; };
    if (k == "--scene") a.scene = next();
    else if (k == "--n") a.n = uint32_t(std::atoi(next()));
    else if (k == "--updates") a.updates = std::atoi(next());
    else if (k == "--runs") a.runs = std::atoi(next());
    else if (k == "--out") a.out = next();
    else if (k == "--drag") { if (std::sscanf(next(), "%d:%d:%lf", &a.dragFrom, &a.dragTo, &a.dragCy) != 3) { std::fprintf(stderr, "--drag U0:U1:CY\n"); return 2; } }
    else if (k == "--no-script") a.script = false;
    else if (k == "--packed") a.sets.emplace_back("packedVectors", std::atoi(next()));
    else if (k == "--settle") a.settle = std::atoi(next());
    else if (k == "--coarse-start") a.sets.emplace_back("coarseStart", std::atoi(next()));
    else if (k == "--freeze-at") a.freezeAt = std::atoi(next());
    else if (k == "--set") {
      const std::string kv = next();
      const size_t eq = kv.find('=');
      if (!eq || eq == std::string::npos) { std::fprintf(stderr, "--set name=value\n"); return 2; }
      const char* value = kv.c_str() + eq + 1;
      char* end;
      const double v = std::strtod(value, &end);
      if (end == value || *end || !std::isfinite(v)) { std::fprintf(stderr, "invalid value in %s\n", kv.c_str()); return 2; }
      a.sets.emplace_back(kv.substr(0, eq), v);
    }
    else if (k == "--sparse") a.sets.emplace_back("sparse", std::atoi(next()));
    else if (k == "--rings") a.sets.emplace_back("sparseRings", std::atoi(next()));
    else if (k == "--k") a.k = std::max(1, std::atoi(next()));
    else if (k == "--window") a.window = std::max(1, std::atoi(next()));
    else if (k == "--dump-phi") a.dumpPhi = next();
    else if (k == "--png") a.png = next();
    else { std::fprintf(stderr, "usage: topopt_solver_trace [--scene S] [--n N] [--updates U] [--runs R] [--out FILE.tsv] [--drag U0:U1:CY] [--no-script] [--packed 0|1] [--k K] [--window W] [--settle N] [--dump-phi FILE] [--png FILE]\n       [--sparse 0|1] [--coarse-start N] [--rings R] [--set name=value] [--freeze-at U]\n"); return 2; }
  }
  const app::Scene* sc = app::findScene(a.scene);
  if (!sc) { std::fprintf(stderr, "unknown scene\n"); return 2; }
  if (a.updates < 0) a.updates = sc->footbridge ? 950 : 700;
  if (a.updates == 0 || a.runs < 1) { std::fprintf(stderr, "--updates and --runs must be positive\n"); return 2; }
  if (a.script && !sc->footbridge && a.dragFrom < 0) { a.dragFrom = 350; a.dragTo = 362; a.dragCy = a.scene == "deck" ? 0.5 : 0.3; }
  try {
    const topopt::Grid grid{2 * a.n, a.n, a.n};
    topopt::SolverParams params = app::solverParams(*sc, grid.ny);
    int deckThick = 0;
    double hrFrac = 0, hrHeight = 0;
    for (const auto& [name, v] : a.sets) {
      if (name == "deckThickCells") deckThick = int(v);
      else if (name == "headroomWidthFrac") hrFrac = v;
      else if (name == "headroom") hrHeight = v;
      else app::setSolverParam(params, name, v);
    }
    // Re-equilibrate the displayed field on the full grid.
    auto frozen = params;
    frozen.designStep = 0;
    frozen.sparse = false;
    frozen.stateEvery = 1;
    frozen.coarseStart = frozen.quarterStart = frozen.coarseOnMove = 0;

    app::Gpu gpu = app::createGpu({.verbose = true});
    app::GpuTimer timer(gpu.device);
    const int capacity = int(std::min(size_t(a.updates), 2 * size_t(a.window)));
    std::vector<Flight> ring;
    ring.reserve(size_t(capacity));
    for (int i = 0; i < capacity; ++i) ring.emplace_back(gpu);
    std::vector<Row> rows(size_t(a.updates));
    double wallS = 1e30;  // wall time of the session (minimum over the runs): close to the GPU time when the GPU was busy throughout
    std::unique_ptr<topopt::Solver> solver;
    app::FootbridgeState fb;
    topopt::Load currentLoad = sc->load;
    for (int run = 0; run < a.runs; run++) {
      solver.reset();
      solver = std::make_unique<topopt::Solver>(gpu.device, grid, params);
      solver->setScene(sc->supports);
      app::FootbridgeConfig start;
      if (sc->footbridge) {
        fb.cfg = app::defaultFootbridgeConfig(grid.lx(), grid.lz());
        if (deckThick > 0) fb.cfg.deckThickCells = deckThick;
        if (hrFrac > 0) fb.cfg.headroomWidthFrac = hrFrac;
        if (hrHeight > 0) fb.cfg.headroom = hrHeight;
        start = fb.cfg;
        fb.rebuild(grid.ny);
        solver->setPrimitives(fb.prims, {.ribbonLoad = true, .totalF = fb.cfg.totalF});
      } else {
        currentLoad = sc->load;
        sc->applyLoad(*solver, currentLoad);
      }
      solver->init();
      app::runUntilReady(gpu, *solver);
      const auto wall0 = std::chrono::steady_clock::now();
      auto collect = [&](int u) { ring[size_t(u % capacity)].collect(gpu, rows[size_t(u)], grid.cells()); };
      for (int u = 0; u < a.updates; u++) {
        if (u >= capacity) collect(u - capacity);
        const int tu = u * a.k;  // the scripts are indexed by the update number
        if (tu == a.freezeAt) solver->setParams(frozen);
        if (sc->footbridge) {
          if (a.script && app::footbridgeMotion(start, tu, fb.cfg)) {
            fb.rebuild(grid.ny);
            solver->setPrimitives(fb.prims, {.ribbonLoad = true, .totalF = fb.cfg.totalF});
          }
        } else if (a.dragFrom >= 0 && tu + a.k > a.dragFrom && tu <= a.dragTo + a.k - 1) {
          const double t = a.dragTo > a.dragFrom ? std::clamp(double(tu - a.dragFrom) / (a.dragTo - a.dragFrom), 0., 1.) : 1.;
          const auto& ld = sc->load;
          sc->moveLoad(currentLoad, {ld.cx * grid.lx(), std::lerp(ld.cy, a.dragCy, t), ld.cz * grid.lz()}, grid);
          sc->applyLoad(*solver, currentLoad);
        }
        Flight& flight = ring[size_t(u % capacity)];
        auto enc = gpu.device.CreateCommandEncoder();
        timer.stamp(enc, 0);
        for (int j = 0; j < a.k; j++) solver->encodeStep(enc);
        timer.stamp(enc, 1);
        flight.submit(gpu, enc, *solver, timer.resolve(enc));
      }
      for (int u = a.updates - capacity; u < a.updates; ++u) collect(u);
      gpu.waitIdle();
      wallS = std::min(wallS, std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count());
    }
    if (!a.out.empty()) {
      std::ofstream f(a.out);
      f << "u\tms\tJ\tC\tvol\tper\tvolFrac\tdefect\trelaxation\tcoarse\n";
      for (size_t u = 0; u < rows.size(); u++) {
        const Row& r = rows[u];
        const auto& st = r.stats;
        f << u << '\t' << r.ms << '\t' << st.J << '\t' << st.C << '\t' << st.vol << '\t'
          << st.per << '\t' << st.volFrac << '\t' << r.defect << '\t' << r.relaxation << '\t' << st.coarse << '\n';
      }
    }
    double total = 0;
    size_t nCoarse = 0;
    std::vector<double> ms;
    for (const Row& r : rows) {
      total += r.ms;
      ms.push_back(r.ms);
      nCoarse += r.stats.coarse;
    }
    std::sort(ms.begin(), ms.end());
    std::printf("%s %ux%ux%u, %d steps of %d, %d runs, %zu coarse, GPU %.3f s, median %.2f ms, max %.2f ms, wall %.3f s\n",
                sc->key.c_str(), grid.nx, grid.ny, grid.nz, a.updates, a.k, a.runs, nCoarse,
                total / 1000, ms[ms.size() / 2], ms.back(), wallS);
    std::printf("  after updates:");
    for (int u : {25, 50, 100, 150, 200, 300, 350, 400, 500, 600, 700, 800, 950}) if (u <= a.updates) std::printf("  %d: J %.4f %.2f%%", u, rows[size_t(u - 1)].stats.J, 100 * rows[size_t(u - 1)].stats.volFrac);
    std::printf("\n  after GPU s:  ");
    double acc = 0;
    size_t at = 0;
    for (double sec : {0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0}) {
      while (at < rows.size() && acc + rows[at].ms <= sec * 1000) acc += rows[at++].ms;
      if (at == 0 || at >= rows.size()) { if (at >= rows.size()) break; continue; }
      std::printf("  %.1f: u%zu J %.4f %.2f%%", sec, at, rows[at - 1].stats.J, 100 * rows[at - 1].stats.volFrac);
    }
    std::printf("\n");
    if (a.settle > 0) {
      solver->setParams(frozen);
      for (int u = 0; u < a.settle; u++) {
        wgpu::CommandEncoder enc = gpu.device.CreateCommandEncoder();
        solver->encodeStep(enc);
        gpu.submit(enc);
        if (u % 8 == 7) gpu.waitIdle();
      }
      const topopt::Stats st = app::readStats(gpu, *solver);
      std::printf("  final design, state relaxed (%d more updates): J %.5f = C %.5f + vol %.5f + per %.5f, material %.3f%%, state residual %.2e\n", a.settle, st.J, st.C,
                  st.vol, st.per, 100 * st.volFrac, st.res);
    }
    if (!a.dumpPhi.empty()) {
      {  // (the design of a coarse grid that may still be running)
        wgpu::CommandEncoder enc = gpu.device.CreateCommandEncoder();
        solver->encodeShow(enc);
        gpu.submit(enc);
      }
      const std::vector<float> phi = gpu.read<float>(solver->phi(), 0, grid.cells());
      app::writeFile(a.dumpPhi, phi.data(), phi.size() * 4);
    }
    if (!a.png.empty()) {
      topopt::RendererOptions ro;
      ro.width = 1280; ro.height = 720;
      topopt::Renderer renderer(gpu.device, grid, solver->phi(), ro);
      wgpu::TextureDescriptor td;
      td.size = {ro.width, ro.height, 1};
      td.format = wgpu::TextureFormat::RGBA8Unorm;
      td.usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::CopySrc;
      wgpu::Texture target = gpu.device.CreateTexture(&td);
      wgpu::CommandEncoder enc = gpu.device.CreateCommandEncoder();
      solver->encodeShow(enc);
      renderer.setView(sc->cam, currentLoad, sc->supports, sc->footbridge ? fb.viewExtras(false) : topopt::ViewExtras{});
      renderer.encodeTo(enc, target.CreateView(), wgpu::TextureFormat::RGBA8Unorm);
      gpu.submit(enc);
      const auto px = gpu.readTexture(target, ro.width, ro.height);
      app::writePng(a.png, ro.width, ro.height, px.data());
    }
    gpu.waitIdle();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
