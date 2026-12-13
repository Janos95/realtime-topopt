#include "solver/inc/grid.wgsl"
@group(0) @binding(1) var<storage, read_write> V: array<f32>;
@group(0) @binding(2) var<storage, read> MASK: array<u32>;
#if SNAPSHOT
@group(0) @binding(3) var<storage, read_write> COPY: array<f32>;
@group(0) @binding(4) var<storage, read> S: array<f32>;
#endif
#include "solver/inc/implicit.wgsl"
#include "solver/inc/elasticity.wgsl"
#include "solver/inc/element.wgsl"

@compute @workgroup_size(32, 4)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= P.nx || g.y >= P.ny) { return; }
  let i = g.x + P.stride * (g.y + g.z * P.ny);
  let v = vec3f(V[i], V[i + P.plane], V[i + 2u * P.plane]);
  let u = (v + prolong(g, P.nex / 2u + 1u, P.ney / 2u + 1u)) * nodeMask(&MASK, g.x, g.y, g.z, P.nx, P.ny);
#if SNAPSHOT
  let w = u * S[167];
  COPY[i] = w.x;
  COPY[i + P.plane] = w.y;
  COPY[i + 2u * P.plane] = w.z;
#else
  V[i] = u.x;
  V[i + P.plane] = u.y;
  V[i + 2u * P.plane] = u.z;
#endif
}
