#include "solver/inc/work.wgsl"
// Accumulate the smooth increment in the coarse basis. Inactive fine
// nodes get the same global correction without a full-grid write.
#include "solver/inc/grid.wgsl"
@group(0) @binding(1) var<storage, read_write> LOW: array<vec4f>;
@group(0) @binding(2) var<storage, read> X: array<Work>;
@compute @workgroup_size(32, 4)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= P.nx || g.y >= P.ny) { return; }
  let j = g.x + (g.y + g.z * P.ny) * P.nx;
  LOW[j] += vec4f(expand(X[j]), 0.0);
}
