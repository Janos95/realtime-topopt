// Solver kernel family 'interpE16'.
#include "solver/inc/design.wgsl"
@group(0) @binding(1) var<storage, read> PHI: array<f32>;
@group(0) @binding(2) var<storage, read_write> E: array<u32>;

#include "solver/inc/f16.wgsl"

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let id = g.x + g.y * nw.x * 256u;
  let nP = P.n >> 1u;
  if (id >= nP) { return; }
  let sxy = P.nex * P.ney;
  let zp = id / sxy;
  let rem = id - zp * sxy;
  let i0 = (2u * zp) * sxy + rem;
  let i1 = i0 + sxy;
  E[id] = pack2f16(Ei(PHI[i0]), Ei(PHI[i1]), ${E_SCALE});
}
