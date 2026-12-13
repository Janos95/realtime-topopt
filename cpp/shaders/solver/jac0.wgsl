#include "solver/inc/work.wgsl"
// Block Jacobi from zero.
struct SmoothU {
  nex: u32, ney: u32, nez: u32, nnx: u32,
  nny: u32, nnz: u32, stride: u32, nPlane: u32,
  omega: f32,
};
@group(0) @binding(0) var<uniform> P: SmoothU;
@group(0) @binding(1) var<storage, read> B: array<Work>;
@group(0) @binding(2) var<storage, read> E: array<u32>;
@group(0) @binding(3) var<storage, read> MASK: array<u32>;
@group(0) @binding(4) var<storage, read_write> Y: array<Work>;
#include "solver/inc/elasticity.wgsl"
#include "solver/inc/element.wgsl"
const E_INV_SC: f32 = ${E_INV_SCALE};

fn ldE(ex: i32, ey: i32, ez: i32) -> f32 {
  if (ex < 0 || ex >= i32(P.nex) || ey < 0 || ey >= i32(P.ney) || ez < 0 || ez >= i32(P.nez)) { return 0.0; }
  let pair = unpack2x16float(E[((u32(ez) >> 1u) * P.ney + u32(ey)) * P.nex + u32(ex)]);
  return select(pair.x, pair.y, (u32(ez) & 1u) != 0u) * E_INV_SC;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let ix = i32(wid.x * 16u + lid.x);
  let iy = i32(wid.y * 16u + lid.y);
  let iz = i32(wid.z);
  if (ix >= i32(P.nnx) || iy >= i32(P.nny) || iz >= i32(P.nnz)) { return; }
  let m = nodeMask(&MASK, u32(ix), u32(iy), u32(iz), P.nnx, P.nny);
  let idx = (u32(iz) * P.nny + u32(iy)) * P.nnx + u32(ix);
  let b = expand(B[idx]);
  let z = P.omega * solveBlock3x3(
    ldE(ix,     iy,     iz),
    ldE(ix - 1, iy,     iz),
    ldE(ix,     iy - 1, iz),
    ldE(ix - 1, iy - 1, iz),
    ldE(ix,     iy,     iz - 1),
    ldE(ix - 1, iy,     iz - 1),
    ldE(ix,     iy - 1, iz - 1),
    ldE(ix - 1, iy - 1, iz - 1),
    b, m);
  Y[idx] = compress(z);
}
