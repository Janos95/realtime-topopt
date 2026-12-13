#include "solver/inc/work.wgsl"
// Restrict the residual by the transpose of nodal interpolation.
// Only the top of the cycle has a physical RHS. Save its residual
// at the same time for the returning smoother.
struct RestrictU {
  nexF: u32, neyF: u32, nezF: u32, nnxF: u32,
  nnyF: u32, nnzF: u32, strideF: u32, nPlaneF: u32,
  nnxC: u32, nnyC: u32, nnzC: u32,
};
@group(0) @binding(0) var<uniform> P: RestrictU;
#if TOP
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> B: array<f32>;
#else
@group(0) @binding(1) var<storage, read> X: array<Work>;
@group(0) @binding(2) var<storage, read> B: array<Work>;
#endif
@group(0) @binding(3) var<storage, read> E: array<u32>;
@group(0) @binding(4) var<storage, read> MASKF: array<u32>;
@group(0) @binding(5) var<storage, read> MASKC: array<u32>;
@group(0) @binding(6) var<storage, read_write> BC: array<Work>;
#if TOP
@group(0) @binding(7) var<storage, read> S: array<f32>;
#endif
#if SPARSE
#include "solver/inc/implicit.wgsl"
#include "solver/inc/active.wgsl"
@group(0) @binding(11) var TILES: texture_3d<u32>;
#endif
#include "solver/inc/elasticity.wgsl"
#include "solver/inc/element.wgsl"
#if TOP
#include "solver/inc/load.wgsl"
#endif
fn loadNode(q: vec3i) -> vec3f {
  let g = vec3u(q);
  if (any(g >= vec3u(P.nnxF, P.nnyF, P.nnzF))) { return vec3f(0); }
#if TOP
  let i = (g.z * P.nnyF + g.y) * P.strideF + g.x;
  var u = vec3f(X[i], X[i + P.nPlaneF], X[i + 2u * P.nPlaneF]);
#if SPARSE
  u += prolong(g, P.nnxC, P.nnyC);
#endif
  return u;
#else
  return expand(X[(g.z * P.nnyF + g.y) * P.nnxF + g.x]);
#endif
}

#include "solver/inc/layer.wgsl"
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let lx = lid.x; let ly = lid.y; let lidx = ly * 16u + lx;
#include "solver/inc/tile.wgsl"
  let cx0 = i32(wid.x * 7u);
  let cy0 = i32(wid.y * 7u);
  let cz0 = i32(wid.z * ${BZC_U});
  let cz1 = min(cz0 + ${BZC}, i32(P.nnzC));
  let bx = 2 * cx0 - 1;
  let by = 2 * cy0 - 1;
  let ex = bx - 1 + i32(lx);
  let ey = by - 1 + i32(ly);
  let validXY = (ex >= 0 && ex < i32(P.nexF) && ey >= 0 && ey < i32(P.neyF));
  let eXY = u32(max(ey, 0)) * P.nexF + u32(max(ex, 0));
  let eSlice = P.nexF * P.neyF;
  let zStart = 2 * cz0 - 2;
  let zEnd = 2 * cz1 - 1;
  var u: mat4x3f;
  var p: mat4x3f;
  var accCur = vec3f(0.0);
  let ci = lidx % 7u;
  let cj = lidx / 7u;
  for (var ez = zStart - 1; ez <= zEnd; ez++) {
    let upper = readLayer(lidx, vec3i(bx - 1, by - 1, ez + 1));
    var f = F8();  // No element above the last node. Reset on every layer.
    if (validXY && ez >= zStart && ez >= 0 && ez < i32(P.nezF)) {
      let ep = unpack2x16float(E[(u32(ez) >> 1u) * eSlice + eXY]);
      let e = ep[u32(ez) & 1u] * ${E_INV_SCALE};
      f = hadamardApply(u[0], u[1], u[2], u[3], upper[0], upper[1], upper[2], upper[3], e);
    }
    if (ez >= 2 * cz0 - 1) {
      scatter(lidx, f, p, 0.0, 0.0);
      var rf = vec3f(0.0);
      if (lx >= 1u && ly >= 1u) {
        let ox = bx + i32(lx - 1u);
        let oy = by + i32(ly - 1u);
        if (ox >= 0 && ox < i32(P.nnxF) && oy >= 0 && oy < i32(P.nnyF) && ez >= 0 && ez < i32(P.nnzF)) {
          let a = gather(lidx, f.f0 + p[0]);
          var m = nodeMask(&MASKF, u32(ox), u32(oy), u32(ez), P.nnxF, P.nnyF);
#if SPARSE
          m = select(vec3f(0.0), m, brickActive(vec3u(u32(ox), u32(oy), u32(ez)), vec3u(P.nexF, P.neyF, P.nezF)));
#endif
#if TOP
          rf = (loadAt(u32(ox), u32(oy), u32(ez)) / S[167u] - a) * m;
          if (lx >= 2u && ly >= 2u && ez >= 2 * cz0) {
            let i = (u32(ez) * P.nnyF + u32(oy)) * P.strideF + u32(ox);
            B[i] = rf.x;
            B[i + P.nPlaneF] = rf.y;
            B[i + 2u * P.nPlaneF] = rf.z;
          }
#else
          rf = (expand(B[(u32(ez) * P.nnyF + u32(oy)) * P.nnxF + u32(ox)]) - a) * m;
#endif
        }
      }
      // Reuse the layer buffer for restriction.
      ux[lidx] = rf.x; uy[lidx] = rf.y; uz[lidx] = rf.z;
      workgroupBarrier();
      if (lidx < 49u) {
        let lxc = 2u * ci + 2u;
        let lyc = 2u * cj + 2u;
        let cidx = lyc * 16u + lxc;
        let sC = readNode(cidx);
        let sE = readNode(cidx - 1u) + readNode(cidx + 1u) + readNode(cidx - 16u) + readNode(cidx + 16u);
        let sK = readNode(cidx - 17u) + readNode(cidx - 15u) + readNode(cidx + 15u) + readNode(cidx + 17u);
        let xySum = sC + 0.5 * sE + 0.25 * sK;
        let relZ = u32(ez - (2 * cz0 - 1));
        if ((relZ & 1u) == 0u) {
          let half = 0.5 * xySum;
          if (relZ > 0u) {
            let ck = u32(cz0) + (relZ >> 1u) - 1u;
            let cx = u32(cx0) + ci;
            let cy = u32(cy0) + cj;
            if (cx < P.nnxC && cy < P.nnyC && ck < P.nnzC) {
              let mc = nodeMask(&MASKC, cx, cy, ck, P.nnxC, P.nnyC);
              let val = (accCur + half) * mc;
              BC[(ck * P.nnyC + cy) * P.nnxC + cx] = compress(val);
            }
          }
          accCur = half;
        } else {
          accCur += xySum;
        }
      }
    }
    workgroupBarrier();
    u = upper;
    p = mat4x3f(f.f4, f.f5, f.f6, f.f7);
  }
}
