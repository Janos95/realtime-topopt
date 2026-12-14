// Runs a scripted solver session for regression tests, field comparisons and timing (cpp/tests).
//   topopt_solver_check <case.txt> <outdir>
// case.txt, one command per line, executed in order:
//   grid nx ny nz            (first)                 param <name> <value>     (SolverParams field)
//   prim ... / setprims ribbonLoad totalF            prescribed regions (see below), also to move them later
//   support x0 y0 z0 x1 y1 z1                        load cx cy cz w wz F [planeF] (wz < 0: not set; also moves the load later)
//   init                                             steps n
//   trace            run one step, print its kernels
//   controls         apply edits while paused
//   clear            release prescribed regions and reinstate the patch load
//   dump <name>      phi, diagnostics and displacement to <outdir>/<name>.{phi,diag,v}
//   hash <name>      their fingerprints on stdout;  render W H studio|classic  fingerprint of a rendered image
//   shaders          WGSL of all pipelines created so far to <outdir>/shaders/
//   time n blocks    GPU time per update: `blocks` blocks of n updates each, timestamps around every block
//   stats            print the objective
#include "common/native.h"
#include "solver_params.h"
#include "topopt/topopt.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>

int main(int argc, char** argv) {
  if (argc < 3) { std::fprintf(stderr, "usage: %s <case.txt> <outdir>\n", argv[0]); return 2; }
  const std::string out = argv[2];
  try {
    std::filesystem::create_directories(out);
    app::Gpu gpu = app::createGpu({.verbose = true});
    topopt::Grid grid;
    topopt::SolverParams params;
    std::vector<topopt::Support> supports;
    std::vector<topopt::Primitive> prims;
    std::unique_ptr<topopt::Solver> solver;
    auto need = [&]() -> topopt::Solver& {
      if (!solver) {
        solver = std::make_unique<topopt::Solver>(gpu.device, grid, params);
        solver->setScene(supports);
      }
      return *solver;
    };
    auto step = [&](int n) {
      for (int k = 0; k < n; k++) {
        wgpu::CommandEncoder enc = gpu.device.CreateCommandEncoder();
        solver->encodeStep(enc);
        gpu.submit(enc);
      }
    };
    std::ifstream in(argv[1]);
    if (!in) throw std::runtime_error(std::string("cannot open ") + argv[1]);
    for (std::string line; std::getline(in, line);) {
      std::istringstream s(line);
      std::string cmd;
      if (!(s >> cmd) || cmd[0] == '#') continue;
      if (cmd == "grid") s >> grid.nx >> grid.ny >> grid.nz;
      else if (cmd == "param") {
        std::string name;
        double value;
        if (!(s >> name >> value)) throw std::runtime_error("expected param <name> <value>");
        app::setSolverParam(params, name, value);
        if (solver) solver->setParams(params);
      } else if (cmd == "support") {
        topopt::Support sp;
        for (double& v : sp.rect) s >> v;
        supports.push_back(sp);
      } else if (cmd == "load") {
        topopt::Load ld;
        s >> ld.cx >> ld.cy >> ld.cz >> ld.w >> ld.wz >> ld.F >> ld.planeF;
        need().setLoad(ld);
      } else if (cmd == "prim") {  // kind role ax ay az bx by bz r t flags headroom headroomWidthFrac
        topopt::Primitive pr;
        uint32_t kind, role;
        s >> kind >> role >> pr.a[0] >> pr.a[1] >> pr.a[2] >> pr.b[0] >> pr.b[1] >> pr.b[2] >> pr.r >> pr.t >> pr.flags >> pr.headroom >> pr.headroomWidthFrac;
        pr.kind = topopt::Primitive::Kind(kind); pr.role = topopt::Primitive::Role(role);
        prims.push_back(pr);
      } else if (cmd == "setprims") {  // ribbonLoad totalF: applies the prim lines since the last setprims
        int ribbon = 1; double totalF = 1;
        s >> ribbon >> totalF;
        need().setPrimitives(prims, {.ribbonLoad = ribbon != 0, .totalF = totalF});
        prims.clear();
      } else if (cmd == "clear") {
        need().clearRegions();
      } else if (cmd == "init") {
        need().init();
        app::runUntilReady(gpu, *solver);
        std::printf("init: reference compliance %.9g, %d levels, %.1f MiB of buffers\n", solver->referenceCompliance(), solver->levels(),
                    double(solver->bufferBytes()) / 1048576.0);
      } else if (cmd == "steps") {
        int n = 0; s >> n;
        step(n);
      } else if (cmd == "trace" || cmd == "controls") {
        auto enc = gpu.device.CreateCommandEncoder();
        if (cmd == "controls") solver->encodeControls(enc);
        else for (const auto& k : solver->encodeStepPerKernel(enc)) std::printf("%s %s\n", k.phase.c_str(), k.kernel.c_str());
        gpu.submit(enc);
      } else if (cmd == "dump" || cmd == "hash") {
        std::string name; s >> name;
        auto field = [&](const char* ext, const wgpu::Buffer& buf, uint64_t n) {
          const auto data = gpu.read<float>(buf, 0, n);
          for (auto x : data) if (!std::isfinite(x)) throw std::runtime_error("nonfinite value in " + name + ext);
          if (cmd == "dump") app::writeFile(out + "/" + name + ext, data.data(), n * 4);
          return (unsigned long long)app::fnv1a(data.data(), n * 4);
        };
        const auto phi = field(".phi", solver->phi(), grid.cells());
        const auto diagnostics = field(".diag", solver->diagnosticsBuffer(), sizeof(topopt::SolverDiagnostics) / sizeof(float));
        const auto v = field(".v", solver->displacement(), solver->displacementFloats());
        if (cmd == "hash") std::printf("hash %s phi %016llx diagnostics %016llx displacement %016llx\n", name.c_str(), phi, diagnostics, v);
      } else if (cmd == "render") {  // render W H studio|classic: fingerprint of the image of the current design
        topopt::RendererOptions ro;
        std::string look;
        s >> ro.width >> ro.height >> look;
        if (look == "classic") ro.look = topopt::RendererOptions::Look::Classic;
        topopt::Renderer R(gpu.device, grid, solver->phi(), ro);
        topopt::Camera cam;
        cam.az = 0.75; cam.el = 0.36; cam.dist = 3.4; cam.fov = 32;
        topopt::ViewExtras extras;
        extras.clearBox = topopt::ViewExtras::Box{{0.6, 0.1, 0.2}, {1.2, 0.6, 0.8}, false};
        R.setView(cam, {0.5, 0.9, 0.5, 0.3, 0.3, 1}, supports, extras);
        wgpu::CommandEncoder enc = gpu.device.CreateCommandEncoder();
        R.encode(enc);
        gpu.submit(enc);
        const auto px = gpu.read(R.output(), 0, uint64_t(ro.width) * ro.height * 4);
        std::printf("hash render %ux%u %s %016llx\n", ro.width, ro.height, look.c_str(), (unsigned long long)app::fnv1a(px.data(), px.size()));
      } else if (cmd == "shaders") {
        std::filesystem::create_directories(out + "/shaders");
        int i = 0;
        for (const auto& sh : solver->shaderSources()) {
          char num[16]; std::snprintf(num, sizeof num, "%03d_", i++);
          std::ofstream f(out + "/shaders/" + num + sh.name + ".wgsl", std::ios::binary);
          f << sh.code;
        }
      } else if (cmd == "stats") {
        const topopt::Stats st = app::readStats(gpu, *solver);
        std::printf("update %llu: J %.6f  C %.6f  vol %.6f  per %.6f  volFrac %.4f  res %.3e\n", (unsigned long long)st.iteration, st.J, st.C, st.vol,
                    st.per, st.volFrac, st.res);
      } else if (cmd == "time") {
        int n = 1, blocks = 10; s >> n >> blocks;
        if (n < 1 || blocks < 1) throw std::runtime_error("time needs positive steps and blocks");
        app::GpuTimer timer(gpu.device);
        std::vector<double> ms;
        for (int b = 0; b < blocks; b++) {
          wgpu::CommandEncoder enc = gpu.device.CreateCommandEncoder();
          timer.stamp(enc, 0);
          for (int k = 0; k < n; k++) solver->encodeStep(enc);
          timer.stamp(enc, 1);
          ms.push_back(gpu.submitTimed(enc, timer).ms() / n);
        }
        std::sort(ms.begin(), ms.end());
        std::printf("time: %d blocks of %d updates at update %llu: min %.3f ms/update, median %.3f, max %.3f\n", blocks, n,
                    (unsigned long long)solver->iteration(), ms.front(), ms[ms.size() / 2], ms.back());
      } else throw std::runtime_error("unknown command " + cmd);
    }
    if (solver) gpu.waitIdle();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
