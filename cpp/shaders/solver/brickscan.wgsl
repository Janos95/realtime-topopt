#include "solver/inc/work.wgsl"
#include "solver/inc/state.wgsl"
// One bit per 4³ brick. Consecutive x bricks share a word.
struct BrickU {
  nex: u32, ney: u32, nez: u32, nnx: u32,
  nny: u32, nnz: u32,
  tol: f32, critical: f32,
}
#if PATCH
#include "solver/inc/load.wgsl"
#endif
@group(0) @binding(0) var<uniform> P: BrickU;
@group(0) @binding(1) var<storage, read> PHI: array<vec4f>;
@group(0) @binding(2) var M: texture_storage_3d<r32uint, write>;
@group(0) @binding(3) var<storage, read> V: array<Work>;
@group(0) @binding(4) var<storage, read> LOW: array<vec4f>;
@group(0) @binding(5) var<uniform> S: Scalars;

fn displacement(b: vec3u) -> vec3f {
  let q = b * 4u;
  let i = q.x + P.nnx * (q.y + P.nny * q.z);
  let c = b * 2u;
  let j = c.x + (P.nex / 2u + 1u) * (c.y + (P.ney / 2u + 1u) * c.z);
  return expand(V[i]) + LOW[j].xyz;
}

// Sample the symmetric strain at brick scale. Highly strained void
// carries load across gaps even when its phase is below the cutoff.
fn strained(b: vec3u) -> bool {
  let d = displacement(b);
  let x = displacement(b + vec3u(1, 0, 0)) - d;
  let y = displacement(b + vec3u(0, 1, 0)) - d;
  let z = displacement(b + vec3u(0, 0, 1)) - d;
  let a = vec3f(x.x, y.y, z.z);
  let h = vec3f(x.y + y.x, x.z + z.x, y.z + z.y);
  let div = x.x + y.y + z.z;
  let e = 16.0 * (${K_LAM} * div * div + 2.0 * ${K_MU} * dot(a, a) + ${K_MU} * dot(h, h));
  return e * S.scale * S.scale > P.critical;
}

var<workgroup> bits: atomic<u32>;

@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let bx = wid.x * 32u + lid.x;
  var hit = false;
  let b = vec3u(bx, wid.yz);
  let nx = P.nex / 4u;
  if (bx < nx) {
    for (var k = 0u; k < 4u; k++) {
      for (var j = 0u; j < 4u; j++) {
        let row = (wid.z * 4u + k) * P.ney + wid.y * 4u + j;
        hit = hit || any(PHI[row * nx + bx] > vec4f(P.tol));
      }
    }
#if PATCH
    // Include every brick touching a loaded node, on both sides of a boundary.
    let start = vec3f(4u * b);
    hit = hit || (all(start <= ceil(L.hi)) && all(start + 4.0 >= floor(L.lo)));
    hit = hit || (L.planeFy != 0.0 && start.y <= ceil(L.hi.y) && start.y + 4.0 >= floor(L.lo.y));
#endif
    hit = hit || strained(b);
  }
  if (hit) { atomicOr(&bits, 1u << lid.x); }
  workgroupBarrier();
  if (lid.x == 0u) { textureStore(M, wid, vec4u(atomicLoad(&bits))); }
}
