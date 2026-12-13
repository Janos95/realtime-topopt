// Prolong a correction and smooth it with one diagonal Newton step
// on a/E(phi) + volume + perimeter. Hold stress fixed across the step.
// Write both the new element stiffness and its first pooled level.
#include "solver/inc/design.wgsl"
@group(0) @binding(1) var<storage, read> PHI: array<f32>;
@group(0) @binding(2) var<storage, read> AE: array<u32>;
@group(0) @binding(3) var D: texture_3d<f32>;
@group(0) @binding(9) var linear: sampler;
@group(0) @binding(5) var<storage, read_write> PHIOUT: array<f32>;
@group(0) @binding(6) var<storage, read_write> E: array<u32>;
@group(0) @binding(7) var<storage, read_write> E1: array<u32>;
#include "solver/inc/f16.wgsl"
#include "solver/inc/element_energy_store.wgsl"
var<workgroup> sh: array<f32, 972>;
var<workgroup> shPool: array<f32, 256>;

#if SPARSE
@group(0) @binding(11) var TILES: texture_3d<u32>;
#endif

fn loadCell(gx: i32, gy: i32, gz: i32, sxy: u32) -> f32 {
  if (gx < 0 || gx >= i32(P.nex) || gy < 0 || gy >= i32(P.ney) || gz < 0 || gz >= i32(P.nez)) {
    return 0.0;
  }
  let idx = u32(gz) * sxy + u32(gy) * P.nex + u32(gx);
#if SPARSE
  // Skip halo reads from tiles that didn't save a snapshot.
  let tile = vec3u(u32(gx) / 16u, u32(gy) / 16u, u32(gz) / ${BZ_DESIGN_U});
  if (textureLoad(TILES, tile, 0).x == 0u) { return 0.0; }
#endif
  let p = PHI[idx];
  if (inPad(u32(gx), u32(gy), u32(gz))) { return p; }
  let uv = (vec3f(f32(gx), f32(gy), f32(gz)) + 0.5) / vec3f(f32(P.nex), f32(P.ney), f32(P.nez));
  let dv = textureSampleLevel(D, linear, uv, 0.0).x * ${D_INV_SCALE} * weight(p);
  return p + clamp(P.step * dv, -P.mv, P.mv);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let lx = lid.x; let ly = lid.y; let lidx = ly * 16u + lx;
#include "solver/inc/tile.wgsl"
  let bx = i32(wid.x * 16u); let by = i32(wid.y * 16u);
  let bz0 = i32(wid.z * ${BZ_DESIGN_U}); let bz1 = min(bz0 + ${BZ_DESIGN}, i32(P.nez));
  let ex = bx + i32(lx); let ey = by + i32(ly);
  let validXY = (ex < i32(P.nex) && ey < i32(P.ney));
  let sxy = P.nex * P.ney;
  // Under-relax continuously as the state becomes less trustworthy.
  let omega = S[165];
  let gq = P.gamn * P.eps;
  let gWell = P.gamn / P.eps;
  var eEven = 0.0;
  let nxc = P.nex >> 1u; let nyc = P.ney >> 1u; let sxyC = nxc * nyc; var poolEven = 0.0; var e1Even = 0.0;
  for (var t = lidx; t < 324u; t += 256u) {
    let gx = bx + i32(t % 18u) - 1;
    let gy = by + i32(t / 18u) - 1;
    sh[t] = loadCell(gx, gy, bz0 - 1, sxy);
    sh[324u + t] = loadCell(gx, gy, bz0, sxy);
  }
  workgroupBarrier();
  var prevSlot = 0u; var curSlot = 1u; var nxtSlot = 2u;
  for (var ez = bz0; ez < bz1; ez++) {
    let nxtOff = nxtSlot * 324u;
    for (var t = lidx; t < 324u; t += 256u) {
      let gx = bx + i32(t % 18u) - 1;
      let gy = by + i32(t / 18u) - 1;
      sh[nxtOff + t] = loadCell(gx, gy, ez + 1, sxy);
    }
    workgroupBarrier();
    var eOut = 0.0;
    if (validXY) {
      let c = (ly + 1u) * 18u + (lx + 1u);
      let curOff = curSlot * 324u;
      let prevOff = prevSlot * 324u;
      let eIdx = u32(ez) * sxy + u32(ey) * P.nex + u32(ex);
      let ce = sh[curOff + c];
      var xNew = ce;
      let q = vec3u(u32(ex), u32(ey), u32(ez));
      if (!inPad(q.x, q.y, q.z)) {
        var lap = 0.0; var nb = 0.0;
        if (ex > 0) { lap += ce - sh[curOff + c - 1u]; nb += 1.0; }
        if (ex + 1 < i32(P.nex)) { lap += ce - sh[curOff + c + 1u]; nb += 1.0; }
        if (ey > 0) { lap += ce - sh[curOff + c - 18u]; nb += 1.0; }
        if (ey + 1 < i32(P.ney)) { lap += ce - sh[curOff + c + 18u]; nb += 1.0; }
        if (ez > 0) { lap += ce - sh[prevOff + c]; nb += 1.0; }
        if (ez + 1 < i32(P.nez)) { lap += ce - sh[nxtOff + c]; nb += 1.0; }
        let a = loadAE(u32(ex), u32(ey), u32(ez), sxy);
        let e = Ei(ce); let de = dEi(ce); let d2e = d2Ei(ce);
        let gr = -a * de / (e * e) + 2.0 * P.nun * ce + gWell * dpsi(ce) + gq * lap;
        let fc = a * (2.0 * de * de / (e * e * e) - d2e / (e * e));
        let dw = max(2.0 - 12.0 * ce * (1.0 - ce), 2.0);
        let h = max(fc, 0.0) + 2.0 * P.nun + gWell * dw + 2.0 * gq * nb + 1e-30;
        let st = clamp(-gr / h, -P.mv, P.mv);
        xNew = mix(PHI[eIdx], ce + st, omega);
#if MASK == 1
        if (underside(q.y) && insidePad(q.x, q.y, q.z)) {
          // Only the uncovered fraction can change.
          xNew = max(sqrt(PAD.bottom), mix(xNew, PHI[eIdx], PAD.bottom));
        }
#endif
      }
      PHIOUT[eIdx] = xNew;
      let eNew = Ei(xNew);
      eOut = eNew;
      if ((ez & 1) == 0) { eEven = eNew; }
      else { E[(u32(ez) >> 1u) * sxy + u32(ey) * P.nex + u32(ex)] = pack2f16(eEven, eNew, ${E_SCALE}); }
    }
    shPool[lidx] = eOut;
    workgroupBarrier();
    if ((lx & 1u) == 0u && (ly & 1u) == 0u && validXY) {
      let s4 = shPool[lidx] + shPool[lidx + 1u] + shPool[lidx + 16u] + shPool[lidx + 17u];
      if ((ez & 1) == 0) {
        poolEven = s4;
      } else {
        let ec = 0.25 * (poolEven + s4);
        let cx = u32(ex) >> 1u;
        let cy = u32(ey) >> 1u;
        let cz = u32(ez) >> 1u;
        if ((cz & 1u) == 0u) {
          e1Even = ec;
        } else {
          E1[(cz >> 1u) * sxyC + cy * nxc + cx] = pack2f16(e1Even, ec, ${E_SCALE_COARSE});
        }
      }
    }
    workgroupBarrier();
    let tmp = prevSlot; prevSlot = curSlot; curSlot = nxtSlot; nxtSlot = tmp;
  }
}
