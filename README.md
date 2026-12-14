# Realtime topology optimization

![Footbridge: dragging the deck's spline and the clearance box while the structure re-forms](media/footbridge.gif)

Drag a bridge deck or a robot wrist and watch the braces split, merge and disappear.
[Try 3D and 2D in the interactive post](https://janosmeny.com/blog/realtime-topology-optimization/).
Both solvers run in your browser on WebGPU.

- The [standalone 3D demo](https://janosmeny.com/realtime-topopt/3d.html) opens on the spline bridge.
  Try the [robot link](https://janosmeny.com/realtime-topopt/3d.html?scene=base),
  [four supports](https://janosmeny.com/realtime-topopt/3d.html?scene=corners) or
  [bridge deck](https://janosmeny.com/realtime-topopt/3d.html?scene=deck) from the scene menu.
  The default desktop grid is 512×256×256 (34 million elements).
- The [standalone 2D demo](https://janosmeny.com/realtime-topopt/) opens at 1024×512.

## How it works

- A **phase field** describes the material on a regular grid of Q1 elements. The objective combines
  compliance, material cost and a Modica–Mortola perimeter penalty.
- **3D** uses the full approximation scheme (FAS) to update displacement and design together.
  During drags the solver reuses the previous shape and does most work at half resolution.
  It adds the coarse correction to the detailed field and refines it on the full grid.
- Both solvers estimate the cost of material changes by holding stresses fixed.
  In 3D this surrogate guides a local Newton step. In **2D** the solver compares four step lengths
  on the surrogate after a multigrid-preconditioned conjugate gradient update.
- The **3D renderer** ray-marches the phase field directly as a volume.
  - Each cell's opacity grows with its phase value.
  - Empty bricks are skipped.
  - Soft shadows and ambient occlusion are cone-traced through a mip pyramid of the volume's transmittance.
  - The material is shaded with a GGX model, lit on a floor, and tone-mapped with AgX.

See [cpp/README.md](cpp/README.md) for details of the coupled solver and the library.

Further reading: P. Penzler, M. Rumpf and B. Wirth, *A phase-field model for compliance shape optimization in
nonlinear elasticity*, ESAIM: COCV 18 (2012).

## Layout

| Path | What |
|---|---|
| `cpp/` | The 3D solver: a C++ library with WGSL shaders, plus a native window, a headless tool and a video recorder. |
| `3d.html`, `cpp/web/` | The 3D page: the same C++ built with Emscripten. |
| `index.html`, `src/`, `demo/` | The 2D demo, in JavaScript and WGSL. |
| `bench/`, `test/`, `tools/` | Benchmarks and checks for the 2D code. |

## Build and run (3D, Linux)

```sh
cpp/tools/fetch_deps.sh dawn ninja glfw     # prebuilt Dawn, ninja and a local GLFW into cpp/third_party
cmake -S cpp -B cpp/build/native -G Ninja -DCMAKE_MAKE_PROGRAM=$PWD/cpp/third_party/tools/ninja
cmake --build cpp/build/native
cpp/build/native/apps/glfw/topopt_window --scene footbridge --n 256
```

In the window, `1`–`4` switch scenes, `G` changes the grid size, `Space` pauses and `R` restarts.

To rebuild the web page after changing C++ or WGSL, run `cpp/tools/build_web.sh`. The tests are run by
`cpp/tests/check.sh`. Both are described in [cpp/README.md](cpp/README.md).

To run the pages locally, serve the repository root, for example with `python3 -m http.server`, and open
`localhost:8000/3d.html`.
