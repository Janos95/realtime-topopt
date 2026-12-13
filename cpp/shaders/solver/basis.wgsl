#include "solver/inc/work.wgsl"
#include "solver/inc/state.wgsl"
// A change of basis only touches coincident nodes. Restriction
// injects the current displacement. On return, adjust the coarse
// coefficients so that V + P low agrees with that displacement.
struct U { nx: u32, ny: u32, nxF: u32, nyF: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> FINE: array<Work>;
@group(0) @binding(2) var<storage, read_write> COARSE: array<Work>;
@group(0) @binding(3) var<storage, read_write> LOW: array<vec4f>;
@group(0) @binding(4) var<storage, read> MASK: array<u32>;
@group(0) @binding(5) var<uniform> F: Scalars;
#if !DOWN
@group(0) @binding(6) var<uniform> C: Scalars;
@group(0) @binding(7) var<storage, read> BASE: array<vec4f>;
fn parent(i: u32) -> vec3f { return BASE[i].xyz; }
#include "solver/inc/prolong.wgsl"
#endif
#include "solver/inc/node.wgsl"

@compute @workgroup_size(32, 4)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= P.nx || g.y >= P.ny) { return; }
  let m = nodeMask(&MASK, g.x, g.y, g.z, P.nx, P.ny);
  let f = 2u * (g.x + (g.y + g.z * P.nyF) * P.nxF);
  let i = g.x + (g.y + g.z * P.ny) * P.nx;
  let h = expand(FINE[f]);
  let scale = 2.0 * F.scale;
#if DOWN
  let v = scale * (h + LOW[i].xyz) * m;
  COARSE[i] = compress(v);
#else
  let v = expand(COARSE[i]);
  let u = v + prolong(g, P.nx / 2u + 1u, P.ny / 2u + 1u);
  LOW[i] = vec4f((C.scale / scale * u - h) * m, 0.0);
#endif
}
