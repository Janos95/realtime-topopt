#include "solver/inc/work.wgsl"
#include "solver/inc/state.wgsl"
#include "solver/inc/grid.wgsl"
@group(0) @binding(1) var<storage, read> V: array<Work>;
@group(0) @binding(2) var<storage, read> MASK: array<u32>;
@group(0) @binding(3) var<storage, read_write> COPY: array<f32>;
@group(0) @binding(4) var<uniform> S: Scalars;
#include "solver/inc/implicit.wgsl"
#include "solver/inc/node.wgsl"

@compute @workgroup_size(32, 4)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= P.nx || g.y >= P.ny) { return; }
  let row = g.y + g.z * P.ny;
  let v = expand(V[g.x + P.nx * row]);
  let u = (v + prolong(g, P.cx, P.cy)) * nodeMask(&MASK, g.x, g.y, g.z, P.nx, P.ny);
  let w = u * S.scale;
  let stride = (P.nx + 15u) & ~15u;
  let plane = stride * P.ny * P.nz;
  let i = g.x + stride * row;
  COPY[i] = w.x;
  COPY[i + plane] = w.y;
  COPY[i + 2u * plane] = w.z;
}
