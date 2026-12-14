# topopt (C++)

Realtime 3D phase-field topology optimization on WebGPU as a C++ library, plus thin frontends: a headless
command-line tool, a recorder, a native window and the web page (the same C++ built with Emscripten). This is the
project's only 3D implementation: the JavaScript one it was ported from is retired (last present in commit 7a7f529).
The 2D demo (`index.html`, `src/`, `demo/main.js`) is separate and still JavaScript.

```
include/topopt/   public API: solver.h (optimizer, prescribed regions), renderer.h (volume ray marcher),
                  spline.h (deck ribbons from a spline), types.h
src/              the library: host code against <webgpu/webgpu_cpp.h>, a small WGSL preprocessor
shaders/          all WGSL (render/, solver/); embedded into the library at build time
apps/headless/    topopt_headless: benchmarks, stills, videos through ffmpeg
                  topopt_record: the footbridge video (scripted drags, overlay, captions, real-time pacing)
apps/glfw/        topopt_window: interactive window (orbit camera, load gizmo, footbridge handles)
apps/web/         the page's module (main.cpp -> topopt_web.js + topopt_web.wasm)
apps/common/      host helpers shared by the frontends (device, readback, timing, PNG, the demo scenes, the
                  footbridge example scene and its 2D overlay)
web/              the web page's static files: page.js and the built module (3d.html in the repository root loads them)
examples/minimal/ how another project uses the library, in one file
tests/            check.sh (fingerprints of solver, renderer and recorder results), page_check.mjs (the web page)
tools/            dependency and web build scripts, regression tools, GPU profiles and traces
third_party/      downloaded dependencies (gitignored)
```

## The library

The library has no window, no file I/O and no event loop. It takes a `wgpu::Device` from the host and records
passes into the host's command encoders:

```cpp
#include <topopt/topopt.h>

topopt::Solver solver(device, {256, 128, 128}, {.gamma = 0.35});
solver.setScene(supports);                      // clamped regions
solver.setLoad(load);                           // load patch; may be called again at any time (dragging)
solver.init();                                  // asynchronous: a few GPU round trips
while (!solver.ready()) { instance.ProcessEvents(); solver.update(); }

topopt::Renderer renderer(device, solver.grid(), solver.phi(), {.width = 1280, .height = 720});

// per frame
solver.update();                                // delivers requested statistics
solver.encodeStep(encoder);                     // one optimizer update (or several)
renderer.setView(camera, load, supports);
renderer.encodeTo(encoder, surfaceView, surfaceFormat);
queue.Submit(...);                              // the host submits
```

`examples/minimal/main.cpp` is a complete program.

### Prescribed regions and distributed loads

Use boxes, capsules, spheres, sleeves and ribbons to prescribe solid or empty regions.
A ribbon is a strip between two points with optional clearance above. It can carry a total
downward force spread evenly over the nodes of its top surface.

```cpp
std::vector<topopt::Primitive> prims;
prims.push_back({.kind = topopt::Primitive::Kind::Box, .role = topopt::Primitive::Role::Void,
                 .a = {0.5, 0.0, 0.2}, .b = {1.5, 0.8, 0.8}});               // keep this box empty
const auto samples = topopt::sampleSpline(controlPoints);                     // centripetal Catmull-Rom
for (auto& p : topopt::ribbonPrimitives(samples, {.width = 0.46, .thickness = 1.0 / ny, .loaded = true}))
  prims.push_back(p);                                                         // a deck along the spline
solver.setPrimitives(prims, {.ribbonLoad = true, .totalF = 1});               // before init(), or at any time later
```

`setPrimitives` can be called every frame. A moving region uncovers the free design it hid.
The footbridge uses a spline through five points, a clearance box and four footings. Adjacent segments
share a continuous height profile. The load and the solid ribbon use the same projection onto that profile.
On the rectangular bridge, `Load::planeF` represents a uniform deck load and `Load::F` a movable patch.
With `planeF` present, `surfacePad` spans the whole plane. Moving the patch sideways leaves the
deck in place. As the deck rises, the underside can pass through a cell, prescribing just the
solid fraction and leaving the rest free to grow or lose material.

The robot link has four mounting eyes joined by an open flange. Four patches clamp the rear
faces. Each eye and the moving wrist use a Z-aligned sleeve with outer radius `r` and bore
radius `t`. Fractional cell coverage smooths both round surfaces. Moving the wrist moves
the bore and the downward force on its lower wall. The optimizer chooses the braces.

### One hierarchy for displacement and design

`Solver` uses a coupled full approximation scheme (FAS) on one geometric hierarchy. Each level
that can start a cycle keeps its nodal displacement and the material phase in each cell.
The levels share the element operator, work vectors and scratch storage.

1. At the starting level, compute the imbalance of forces, the design gradient and the costs
   in a single element sweep. For fixed material the best displacement scale along the current
   direction is `(f·u)/(u·K u)`. The cycle applies part of this change because the grid
   corrections also adjust displacement. Large imbalances slow the material update.
2. Going down, inject displacement and average stiffness. Use at least three quarters of
   the RMS stiffness to retain the effect of a thin member crossing a soft region.
   Restrict the force imbalance with
   the transpose of trilinear interpolation and average the design gradient. These two defects
   define shifted coarse equations whose values at zero change reproduce the restricted fine
   defects. A local model predicts a material increment. Include its effect on both defects
   before descending again. Use a Chebyshev polynomial for displacement at the smallest level.
3. Going up, use work between the old and interpolated displacements to correct the material.
   Include the resulting stiffness change in the block Jacobi step for displacement. At the
   starting level, smooth the remaining design error with a
   diagonal Newton step on the fixed-stress cost `a / E(x)` plus volume and interface penalties.
   With exact equilibrium this cost bounds compliance. The live cycle is approximate and
   individual updates may increase the objective. It does no global design line search.

The phase and the smooth part of the displacement use f32. The local displacement and
correction vectors use three signed 18-bit components with a shared exponent per node.
Set `packedVectors = false` to store those vectors in f32.
The previous displacement increment fits in the spare word alongside the smooth field.
The GPU runs the whole cycle without a CPU decision between passes.

`coarseStart` selects the length of the initial coarse visit. `quarterStart` uses quarter resolution
for the first part of that visit. An edit can start another visit of up to `coarseOnMove` updates,
with shorter visits for small movements. Unsupported depths are skipped. The demo starts at half
resolution.

The demo enables `followLoad`, an optional geometric warm start. On a load edit it shifts the
previous design and displacement, even while paused. A cantilever moves in proportion
to its distance from the fixed end, up to the loaded patch. Deck motion tapers toward the floor.
All scenes interpolate free material against empty space beyond the grid, so even a subcell move
can pull it away from a face. Prescribed geometry is then reapplied. This changes the starting
point and can affect the final shape. The objective stays the same. Leave `followLoad` off
(the library default) to start each edit from the previous fields in place.

On entry, store the fine field and the restriction of its free phase. On return, interpolate the
**change** relative to that restriction. An unchanged coarse field gives a zero correction.
Where the interface moves, the interpolant accounts for the change in cell size. Reapply the
prescribed geometry at each level. While paused, use `encodeControls` to apply edits on the
same grids without advancing the optimizer. With `deferShow`, call `encodeShow` once after
the frame's controls or updates. `phi()` always refers to the same full-size buffer. Displaying
an intermediate iterate does not consume the saved detail.

With `sparse`, 4×4×4 bricks containing material, a patch load or appreciable sampled strain
activate nearby work plus a halo. The displacement has a local term and a smooth term interpolated
from the next grid. Only active tiles do local work. The smooth term advances everywhere, so an
inactive brick can move with its neighbors. An edit invalidates the local residual and recomputes
the active set. It does not require a dense fine-grid elasticity pass. Moving geometry can still
require a full-field warp. `stateEvery` lets several fine design updates share one stress estimate.
The first update after an edit always recomputes it.

### Diagnostics and integration

The [public header](include/topopt/solver.h) lists solver parameters and their defaults.
Use `activeGrid()` for the grid that produced the latest update. `requestStats()` asynchronously
copies the first eight values of `SolverDiagnostics` (32 bytes). The trace tool reads the
whole 64-byte record from `diagnosticsBuffer()` to include the defect and relaxation.
Both use `SolverDiagnostics::Totals::stats()` for the objective and material fraction.

- `onCoarseGrid()` predicts the next update. The reference compliance is computed on the
  opening grid and scaled between levels in unit-element coordinates. Its value depends on
  that initial discretization. Use the same normalization when comparing runs.
  `Stats::J` combines a variational estimate of compliance from the last state cycle with the volume
  and perimeter evaluated at the start of that same cycle. To compare designs, freeze the phase
  (`designStep = 0`), disable sparse work, finish any coarse visit and converge the state with fixed data.
- `init()`, `requestStats()` and the diagnostic `displacement()` snapshot submit their own commands.
  A snapshot uses a separate buffer allocated on demand, with each row padded to 16 floats.
  Call `setLoad`, `setPrimitives`, `setParams` and `Renderer::setView` between submissions. They can
  write uniforms immediately. While paused, call `encodeControls` and `encodeShow` to display edits.
- Use one thread for the device. Process events and call `solver.update()` for asynchronous results.
  The browser processes WebGPU events automatically.
- Each axis must be divisible by four. Grids with several factors of two give the elasticity cycle
  a small coarsest level. At 512×256×256 the demo uses about 1.1–1.2 GiB of solver buffers.
  Textures, presentation and the driver require additional memory. Request the adapter's
  `maxBufferSize` and `maxStorageBufferBindingSize` limits for large grids.
- `nu`, `e0` and `packedVectors` are fixed at construction. Other parameters can change between updates.
  Invalid arguments can throw `std::invalid_argument` or `std::logic_error`. The host owns the
  device error callback.

### Using it from another CMake project

```cmake
find_package(Dawn CONFIG REQUIRED)                 # or however your project gets WebGPU
set(TOPOPT_WEBGPU_TARGET dawn::webgpu_dawn)
add_subdirectory(third_party/realtime-topopt/cpp)    # or FetchContent with SOURCE_SUBDIR cpp
target_link_libraries(app PRIVATE topopt::topopt)
```

The library target only needs the WebGPU headers: `<webgpu/webgpu_cpp.h>` as shipped by Dawn and by Emscripten's
emdawnwebgpu port. It does not build or link Dawn. Where the headers come from, in this order:

| option | meaning |
| --- | --- |
| `TOPOPT_WEBGPU_TARGET` | a target of yours that carries the include path (and usually the implementation) |
| `TOPOPT_WEBGPU_INCLUDE_DIR` | a directory that contains `webgpu/webgpu_cpp.h` |
| (Emscripten) `TOPOPT_EMDAWNWEBGPU_PORT` | value of `--use-port`; default: the port built into Emscripten |
| an existing `dawn::webgpu_dawn` / `webgpu_dawn` target | Dawn added by the parent project |
| `find_package(Dawn)` | e.g. `-DDawn_DIR=<prefix>/lib64/cmake/Dawn`, or the prebuilt package in `third_party/dawn` |

`TOPOPT_BUILD_APPS` and `TOPOPT_BUILD_TOOLS` (on only when this is the top-level project) build the frontends and
check tools; only those link a WebGPU implementation. C++20 is required (by `webgpu_cpp.h`).

`webgpu_cpp.h` is not a stable API: the library is tested against the Dawn release pinned in `tools/fetch_deps.sh`
(v20261209) and against v20260911. One emdawnwebgpu limitation to know about when you pass a `PassTimestamps`
hook on the web: its glue forwards an unset begin/end query index as 4294967295, which browsers reject, so set
both indices there.

## Building the frontends

```sh
cpp/tools/fetch_deps.sh            # prebuilt Dawn + ninja into cpp/third_party (checksums verified)
cmake -S cpp -B cpp/build/native -G Ninja -DCMAKE_MAKE_PROGRAM=$PWD/cpp/third_party/tools/ninja
cmake --build cpp/build/native

cpp/build/native/apps/headless/topopt_headless --scene deck --n 128 --updates 300 --bench --png deck.png
cpp/build/native/apps/headless/topopt_headless --scene deck --n 256 --updates 1000 --drag 450:462:0.5 \
    --video morph.mp4 --realtime --timing-runs 2 --ffmpeg node_modules/ffmpeg-static/ffmpeg
```

`fetch_deps.sh` takes component names: `dawn` (default), `ninja` (default), `dawn-ref`, `emscripten`, `glfw`, `all`.
It pins versions and SHA-256 checksums; everything lands in `cpp/third_party/`, which is gitignored.

**Window** (`topopt_window`) uses GLFW 3.4. Run `cpp/tools/fetch_deps.sh glfw` for a local Linux build
and then reconfigure CMake. Use `1` through `4` for scenes, `G` for grid size, `Space` to pause, `R` to
restart, `L` to switch the lighting and `Esc` to quit. Drag the background to orbit and scroll to zoom.

Drag a colored arrow to move the load along one axis or a square to move within its plane.
The red arrow marked **F** shows the downward force. On the flat bridge drag the center dot
across the deck, or drag **F** to change its height.
On the footbridge, hover or click a white spline point or the orange clearance handle to reveal
that handle's arrows and squares. Drag the point itself to move across the bridge. Click the
background to hide the handles. The web page uses the same constraints.

`--report SECONDS` prints pacing and exits. Use `--platform x11|wayland`,
`--present fifo|mailbox|immediate` or `--fullscreen` to choose the display settings.
The Linux backends have been exercised. The Win32 surface path is untested. macOS needs a Metal layer.

**Native interaction replays**

```sh
for scene in base corners deck footbridge; do
  cpp/build/native/apps/glfw/topopt_window --scene "$scene" --n 256 --replay || break
done
```

| Scene | Gestures |
| --- | --- |
| `base` | Lower the robot wrist, shorten the arm, then pull up and across with the XY square. |
| `corners` | Bring the load toward the viewer, raise it, sweep across the depth and correct the overshoot in the YZ plane. |
| `deck` | Move the load toward one end, lower the deck and cross to the other pier in the XZ plane. |
| `footbridge` | Dip and raise the middle of the deck, orbit overhead, bend the outer handles in opposite directions, push the clearance box under the span and inspect from the side. |

The native window and desktop web page default to 512×256×256 (`--n 256` or `?n=256`).
The web page opens the spline bridge and starts at 256×128×128 on small touchscreens.
Each frontend reuses a solver across all four scenes. Allow about 4 GB of GPU memory at this size.
Use `--n 128` or `?n=128` for a 256×128×128 grid.
The script in `apps/glfw/main.cpp` starts after solver setup. Each gesture picks the on-screen handle and
feeds eased pointer positions through the native mouse handlers. A dot shows the pointer during drags.
There are 240 frames for the opening and another 240 to settle after the last gesture. Timing follows
presented frames, so slower frames stretch a drag. The default scheduler adapts to GPU time. Use `--k 2`
for repeatable update counts with the same inputs. Esc stops the run.

The report gives each drag's endpoint (domain coordinates or camera azimuth, elevation and distance),
its longest frame interval, and overall pacing. Both modes check picking, edits and solver statistics.
`--selftest` samples every fourth frame of the same script. These checks require a display and GPU.

**Recorder** (`topopt_record`): the footbridge video. A scripted session (the deck emerges, two control points
are dragged, the clearance box is pushed under the deck, the camera orbits; 950 frames) is rendered with the cursor,
the handles and the load glyph drawn over it, plus a label and captions.

```sh
cpp/build/native/apps/headless/topopt_record --n 256 --size 1920x1080 --timing-runs 2 \
    --out footbridge.mp4 --ffmpeg node_modules/ffmpeg-static/ffmpeg --stills
```

The recorder, window and page share `apps/common/schedule.h`. The automatic scheduler starts
each scene with three updates. It runs one update per frame while a control is held,
including pauses between mouse events. Otherwise it runs one to three updates per frame,
using the solver and renderer's combined
GPU time to work toward an 11 ms budget.
Set `--k K` to fix the number of updates or `--budget MS` to change the budget. The native window
waits once for the setup preview when a scene becomes ready. There is no such wait during drags.
The recorder also accepts `--sparse`, `--coarse-start` and `--coarse-on-move`.

The first recording pass fixes the update counts. `--timing-runs` repeats that sequence without
pixel readback. Each frame is held for at least 1/60 s or the fastest measured GPU time for that
frame, whichever is longer. This excludes presentation and input latency. Outputs include the H.264
video, a `.perupdate.mkv` with one image per frame of the loop, a `.json` timing log and `.ass`
captions. `--frame-hashes FILE` with `--k` produces fingerprints without ffmpeg.

**Web page**: `3d.html` in the repository root loads `cpp/web/page.js`, which imports `cpp/web/topopt_web.js`
(+ `topopt_web.wasm`), the Emscripten build of `apps/web/main.cpp` and the library. `page.js` keeps the DOM side
(controls, status, the gizmo and footbridge handles drawn on a 2D overlay); device, solver, renderer and the frame
scheduler are C++. URL parameters: `?n=`, `?scene=base|corners|deck|footbridge`, `?k=`, `?budget=`, `?maxpix=`,
`?look=classic`, `?readback=1`, `?orbit=1`. Both demos share the grid selector and overlay sizing in `demo/display.js`.
The 3D render size is set when a scene starts or restarts. The 2D image uses one pixel per cell.
Resizing the browser scales the image and redraws the controls at screen resolution.
`?readback=1` is an explicit testing option for headless browsers without a GPU swap chain.

```sh
cpp/tools/fetch_deps.sh emscripten
cpp/tools/build_web.sh             # builds in cpp/build/web, puts topopt_web.js and topopt_web.wasm into cpp/web/
cpp/tools/build_web.sh --check     # fails if the two files in cpp/web/ are not what the sources produce
python3 -m http.server 8080 --bind 127.0.0.1     # then open http://127.0.0.1:8080/3d.html
```

The two built files are committed: the page is served by GitHub Pages straight from the
repository, without a build step. **After changing C++ or WGSL, rerun `build_web.sh` and commit the result**,
otherwise the page keeps running the old code. The build is reproducible here (same bytes from the same sources with
the pinned emsdk).

**No prebuilt Dawn for your platform?** Either point CMake at any Dawn install (`-DDawn_DIR=...`), or build it:

```sh
git clone https://dawn.googlesource.com/dawn && cd dawn && git checkout <revision from fetch_deps.sh>
cmake -S . -B out -G Ninja -DCMAKE_BUILD_TYPE=Release -DDAWN_FETCH_DEPENDENCIES=ON -DDAWN_ENABLE_INSTALL=ON \
      -DDAWN_BUILD_SAMPLES=OFF -DDAWN_BUILD_TESTS=OFF -DTINT_BUILD_TESTS=OFF -DTINT_BUILD_CMD_TOOLS=OFF
cmake --build out && cmake --install out --prefix <prefix>      # then -DDawn_DIR=<prefix>/lib/cmake/Dawn
```

(Building Dawn needs Python 3 and a recent Clang or GCC, and takes a while. This path was not run here; the
prebuilt releases at https://github.com/google/dawn/releases were used.)

## Shaders

All WGSL lives in `shaders/` and is embedded by `cmake/embed_wgsl.cmake`. `src/wgsl.cpp` is a small preprocessor
that specializes the files at run time: `#include "dir/file.wgsl"` (optionally with one `NAME=text` argument),
`#if / #elif / #else / #endif` over flags (`==`, `!=`, `!`, `&&`, `||`), and `${NAME}` substitution.

The renderer kernels live in `shaders/render/`. In `shaders/solver/`, `resrest` restricts both defects,
`sum` finishes the reductions, `bjac` returns the coupled correction and `relax` smooths
the design. `downphi`, `upphi` and `basis` change the active resolution. The common definitions live
in `inc/`. `Solver::shaderSources()` returns the expanded code for the pipelines created so far.

## Solver tools

`topopt_solver_trace` records GPU time and the objective for each step. Its default footbridge
sequence uses the same two spline drags and clearance-box slide as `topopt_record`. Use
`--settle` for a final solve with the design frozen. `topopt_solver_profile` times individual
kernels. Both accept `--packed 0` to use f32 vectors.

```sh
cpp/build/native/apps/topopt_solver_trace --scene footbridge --n 256 --out trace.tsv --settle 20
cpp/build/native/apps/topopt_solver_profile --scene base --n 256 --at 120,350 --reps 5
```

The trace tool's `--set name=value` and the checker's `param name value` use the field
names in `SolverParams`. `designStep` scales the coarse design correction, `softMoveLimit`
limits the predictor and corrector through their curvature, and `moveLimit` bounds each
prolongated correction and local smoothing step. In a checker script, `dump pose` writes
the design to `pose.phi`, the `SolverDiagnostics` record to `pose.diag` and the padded
displacement to `pose.v`.

## Tests

```sh
cpp/tools/fetch_deps.sh dawn-ref
cmake -S cpp -B cpp/build/ref -G Ninja -DCMAKE_MAKE_PROGRAM=$PWD/cpp/third_party/tools/ninja \
      -DDawn_DIR=$PWD/cpp/third_party/dawn-v20260911.162847/lib64/cmake/Dawn && cmake --build cpp/build/ref
cpp/tests/check.sh                 # solver sessions and the recorder's frames against stored fingerprints
node cpp/tests/page_check.mjs 64   # the web page in headless Chromium (needs `npm install` for playwright)
cpp/build/native/apps/glfw/topopt_window --scene footbridge --n 64 --selftest    # the window (needs a display)
```

`check.sh` first runs `tests/hierarchy.py`. These numerical checks cover fine-detail preservation,
uniform compression, restart, moving constraints, fractional deck coverage, load interpolation, energy,
displacement snapshots and sparse versus dense equilibrium after edits. It then compares the
scripted solver cases and two recordings at 320×180 with `tests/golden/`. The recordings use the
demo options with `--k 2` and a dense fine-only configuration with `--k 1`.

Exact fingerprints depend on Dawn and the GPU driver. The reference uses the pinned Dawn
build above with NVIDIA Vulkan. Use `check.sh <build dir>` to choose a build.
After checking an intentional change, `check.sh <build dir> --update` refreshes the fingerprints.

`page_check.mjs` exercises the readback path of `3d.html` in Chromium, switches scenes and
drags the load, spline points and clearance box. It checks the resulting positions, unchanged
coordinates, solver statistics and browser errors. The native replays call the actual mouse handlers
directly, bypassing window-system event delivery.
