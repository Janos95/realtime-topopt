// Fine surrogate gradient and objective sums, fused with restriction along x.
#include "solver/inc/design.wgsl"
@group(0) @binding(1) var<storage, read> PHI: array<f32>;
@group(0) @binding(2) var<storage, read> AE: array<u32>;
@group(0) @binding(3) var<storage, read_write> OUT: array<u32>;
@group(0) @binding(5) var<storage, read_write> PART: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> OLD: array<f32>;
#include "solver/inc/f16.wgsl"
#include "solver/inc/element_energy_store.wgsl"
#if SPARSE
@group(0) @binding(11) var TILES: texture_3d<u32>;
#endif
var<workgroup> shG: array<f32,288>;
var<workgroup> sums: array<vec4f, 256>;

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let wgIdx = (wid.z * nwg.y + wid.y) * nwg.x + wid.x;
  let lx = lid.x + 16u * lid.y;
#if SPARSE
  if (textureLoad(TILES, wid, 0).r == 0u) {
    if (lx == 0u) { PART[wgIdx] = vec4f(0.0); }
    return;
  }
#endif
  let bx = 16u * wid.x;
  let by = 16u * wid.y;
  let y = by + lid.y;
  let bz0 = wid.z * ${BZ_DESIGN_U};
  let bz1 = min(bz0 + ${BZ_DESIGN_U}, P.nez);
  let sxy = P.nex * P.ney;
  var accVol = 0.0; var accPer = 0.0; var accChi = 0.0; var accPhi = 0.0;
  var even = 0.0;
  for (var ez = bz0; ez < bz1; ez++) {
    for (var t = lx; t < 288u; t += 256u) {
      let ey = by + t / 18u;
      let u = t % 18u;
      if (ey >= P.ney) { continue; }
      let ex = clamp(bx + u, 1u, P.nex) - 1u;
      let i = ez * sxy + ey * P.nex + ex;
      let ce = PHI[i];
      var lap = 0.0;
      var edge = 0.0;
      if (ex > 0u) { lap += ce - PHI[i - 1u]; }
      if (ex + 1u < P.nex) { let d = ce - PHI[i + 1u]; lap += d; edge += d * d; }
      if (ey > 0u) { lap += ce - PHI[i - P.nex]; }
      if (ey + 1u < P.ney) { let d = ce - PHI[i + P.nex]; lap += d; edge += d * d; }
      if (ez > 0u) { lap += ce - PHI[i - sxy]; }
      if (ez + 1u < P.nez) { let d = ce - PHI[i + sxy]; lap += d; edge += d * d; }
      let e = Ei(ce); let de = dEi(ce);
      let k = loadAE(ex, ey, ez, sxy) / (e * e);
      let gRaw = (-k * de + 2.0 * P.nun * ce + P.gamn * (P.eps * lap + dpsi(ce) / P.eps)) * weight(ce);
      shG[t] = select(gRaw, 0.0, inPad(ex, ey, ez));
      if (u == 0u || u > 16u || bx + u > P.nex) { continue; }
      OLD[i] = ce;
      let ce2 = ce * ce;
      accVol += P.nun * ce2;
      accPer += P.gamn * (0.5 * P.eps * edge + psi(ce) / P.eps);
      accChi += ce2;
      accPhi += ce;
    }
    workgroupBarrier();
    if (lid.x < 8u && y < P.ney && bx + 2u * lid.x < P.nex) {
      let k = 18u * lid.y + 2u * lid.x + 1u;
      let v = (shG[k - 1u] + shG[k + 2u]) * 0.125 + (shG[k] + shG[k + 1u]) * 0.375;
      if ((ez & 1u) == 0u) {
        even = v;
      } else {
        OUT[((ez / 2u) * sxy + y * P.nex + bx) / 2u + lid.x] = pack2f16(even, v, ${G_SCALE});
      }
    }
    workgroupBarrier();
  }
  sums[lx] = vec4f(accVol, accPer, accChi, accPhi);
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lx < s) { sums[lx] += sums[lx + s]; }
    workgroupBarrier();
  }
  if (lx == 0u) {
    PART[wgIdx] = sums[0];
  }
}
