#include "solver/inc/work.wgsl"
// Block-Jacobi smoothing with optional prolongation. TOP is the last
// sweep of the cycle and adds to the persistent displacement.
struct SmoothU {
  nex: u32, ney: u32, nez: u32, nnx: u32,
  nny: u32, nnz: u32, stride: u32, nPlane: u32,
  omega: f32, nnxC: u32, nnyC: u32, nnzC: u32,
};
@group(0) @binding(0) var<uniform> P: SmoothU;
#if INERTIA
@group(0) @binding(8) var<storage, read> S: array<f32>;
#endif
#if TOP
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(5) var<storage, read_write> Y: array<f32>;
@group(0) @binding(7) var<storage, read_write> PART: array<vec4f>;
#else
@group(0) @binding(1) var<storage, read> X: array<Work>;
@group(0) @binding(2) var<storage, read> B: array<Work>;
@group(0) @binding(5) var<storage, read_write> Y: array<Work>;
#endif
@group(0) @binding(3) var<storage, read> E: array<u32>;
@group(0) @binding(4) var<storage, read> MASK: array<u32>;
#if PROLONG
@group(0) @binding(6) var<storage, read> XC: array<Work>;
#endif
#if SPARSE
#include "solver/inc/active.wgsl"
@group(0) @binding(11) var TILES: texture_3d<u32>;
#endif
#include "solver/inc/elasticity.wgsl"
#include "solver/inc/element.wgsl"
fn loadBRaw(ix: i32, iy: i32, iz: i32) -> vec3f {
  let row = u32(iz) * P.nny + u32(iy);
#if TOP
  let idx = row * P.stride + u32(ix);
  return vec3f(B[idx], B[idx + P.nPlane], B[idx + 2u * P.nPlane]);
#else
  return expand(B[row * P.nnx + u32(ix)]);
#endif
}
#if PROLONG
fn parent(i: u32) -> vec3f { return expand(XC[i]); }
#include "solver/inc/prolong.wgsl"
#endif
fn loadNode(q: vec3i) -> vec3f {
  let g = vec3u(q);
  if (any(g >= vec3u(P.nnx, P.nny, P.nnz))) { return vec3f(0); }
  var u = vec3f(0);
#if !TOP
  u = expand(X[(g.z * P.nny + g.y) * P.nnx + g.x]);
#endif
#if PROLONG
  u += prolong(g, P.nnxC, P.nnyC);
#endif
  return u;
}

#include "solver/inc/layer.wgsl"
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let lx = lid.x; let ly = lid.y; let lidx = ly * 16u + lx;
#include "solver/inc/tile.wgsl"
  let bx = i32(wid.x * 15u); let by = i32(wid.y * 15u);
  let bz0 = i32(wid.z * ${BZ_U}); let bz1 = min(bz0 + ${BZ}, i32(P.nnz));
  let ex = bx - 1 + i32(lx); let ey = by - 1 + i32(ly);
  let validXY = (ex >= 0 && ex < i32(P.nex) && ey >= 0 && ey < i32(P.ney));
  let eXY = u32(max(ey, 0)) * P.nex + u32(max(ex, 0));
  let eSlice = P.nex * P.ney;
  var u: mat4x3f;
  var p: mat4x3f;
  var prevE = 0.0;
#if TOP
  var accRZ = 0.0; var accRR = 0.0;
#endif
  for (var ez = bz0 - 2; ez < bz1; ez++) {
    let upper = readLayer(lidx, vec3i(bx - 1, by - 1, ez + 1));
    var curE = 0.0;
    var f = F8();  // No element above the last node. Reset on every layer.
    if (validXY && ez >= bz0 - 1 && ez >= 0 && ez < i32(P.nez)) {
      let ep = unpack2x16float(E[(u32(ez) >> 1u) * eSlice + eXY]);
      curE = select(ep.x, ep.y, (ez & 1) != 0) * ${E_INV_SCALE};
      f = hadamardApply(u[0], u[1], u[2], u[3], upper[0], upper[1], upper[2], upper[3], curE);
    }
    if (ez >= bz0) {
      scatter(lidx, f, p, curE, prevE);
      if (lx >= 1u && ly >= 1u) {
        let ox = bx + i32(lx - 1u); let oy = by + i32(ly - 1u);
        if (ox < i32(P.nnx) && oy < i32(P.nny)) {
          let a = gather(lidx, f.f0 + p[0]);
          let e0 = curE; let e1 = right[lidx - 1u].w; let e2 = right[lidx - 16u].w; let e3 = right[lidx - 17u].w;
          let e4 = prevE; let e5 = top[lidx - 1u].w; let e6 = top[lidx - 16u].w; let e7 = top[lidx - 17u].w;
          let u_self = u[0];
          let m = nodeMask(&MASK, u32(ox), u32(oy), u32(ez), P.nnx, P.nny);
          var b_val = loadBRaw(ox, oy, ez) * m;
#if SPARSE
          b_val = select(vec3f(0.0), b_val, brickActive(vec3u(u32(ox), u32(oy), u32(ez)), vec3u(P.nex, P.ney, P.nez)));
#endif
          let delta = P.omega * solveBlock3x3(e0, e1, e2, e3, e4, e5, e6, e7, b_val - a, m);
          let u_new = (u_self + delta) * m;
#if TOP
          let idx = (u32(ez) * P.nny + u32(oy)) * P.stride + u32(ox);
#if SPARSE
          let next = delta * m;
#else
          let next = u_new;
#endif
          Y[idx] += next.x;
          Y[idx + P.nPlane] += next.y;
          Y[idx + 2u * P.nPlane] += next.z;
          accRZ += dot(b_val, u_new);
          accRR += dot(b_val, b_val);
#else
          let i = (u32(ez) * P.nny + u32(oy)) * P.nnx + u32(ox);
#if INERTIA
          Y[i] = compress(u_new + S[164] * expand(Y[i]) * m);
#else
          Y[i] = compress(u_new);
#endif
#endif
        }
      }
    }
    workgroupBarrier();
    u = upper;
    p = mat4x3f(f.f4, f.f5, f.f6, f.f7);
    prevE = curE;
  }
#if TOP
  uy[lidx] = accRZ;
  uz[lidx] = accRR;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lidx < s) {
      uy[lidx] += uy[lidx + s];
      uz[lidx] += uz[lidx + s];
    }
    workgroupBarrier();
  }
  if (lidx == 0u) {
    let wgIdx = (wid.z * nwg.y + wid.y) * nwg.x + wid.x;
    PART[wgIdx] = vec4f(uy[0], uz[0], 0., 0.);
  }
#endif
}
