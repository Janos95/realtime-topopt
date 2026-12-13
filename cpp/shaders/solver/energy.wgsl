// Accumulate f.u and u.K.u and store the squared stress weights of
// the complementary-energy surrogate at the current displacement.
struct UpdU {
  nex: u32, ney: u32, nez: u32, nnx: u32,
  nny: u32, nnz: u32, stride: u32, nPlane: u32,
  invCref: f32,
};
@group(0) @binding(0) var<uniform> P: UpdU;
@group(0) @binding(1) var<storage, read> VIN: array<f32>;
@group(0) @binding(3) var<storage, read> E: array<u32>;
@group(0) @binding(4) var<storage, read> MASK: array<u32>;
@group(0) @binding(5) var<storage, read> S: array<f32>;
@group(0) @binding(7) var<storage, read_write> AE: array<u32>;
@group(0) @binding(8) var<storage, read_write> PART: array<vec4f>;

#include "solver/inc/load.wgsl"
#if SPARSE
#include "solver/inc/implicit.wgsl"
@group(0) @binding(11) var TILES: texture_3d<u32>;
#endif
#include "solver/inc/f16.wgsl"
#include "solver/inc/elasticity.wgsl"
#include "solver/inc/element.wgsl"
var<workgroup> suX: array<f32, 578>;
var<workgroup> suY: array<f32, 578>;
var<workgroup> suZ: array<f32, 578>;
fn loadNode(ix: i32, iy: i32, iz: i32, own: bool, acc: ptr<function, vec2f>) -> vec3f {
  if (ix < 0 || ix >= i32(P.nnx) || iy < 0 || iy >= i32(P.nny) || iz < 0 || iz >= i32(P.nnz)) {
    return vec3f(0.0);
  }
  let ux = u32(ix); let uy = u32(iy); let uz = u32(iz);
  let m = nodeMask(&MASK, ux, uy, uz, P.nnx, P.nny);
  let idx = (uz * P.nny + uy) * P.stride + ux;
  var v = vec3f(VIN[idx], VIN[idx + P.nPlane], VIN[idx + 2u * P.nPlane]);
#if SPARSE
  v += prolong(vec3u(ux, uy, uz), P.nex / 2u + 1u, P.ney / 2u + 1u);
#endif
  v *= S[167] * m;
  if (own) {
    let f = loadAt(ux, uy, uz).y * m.y;
    *acc += f * vec2f(v.y, f);
  }
  return v;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let lx = lid.x; let ly = lid.y; let lidx = ly * 16u + lx;
#include "solver/inc/tile.wgsl"
  let bx = i32(wid.x * 16u); let by = i32(wid.y * 16u);
  let bz0 = i32(wid.z * ${BZ_U}); let bz1 = min(bz0 + ${BZ}, i32(P.nez));
  let ex = bx + i32(lx); let ey = by + i32(ly);
  let validXY = (ex < i32(P.nex) && ey < i32(P.ney));
  let eXY = u32(ey) * P.nex + u32(ex);
  let eSlice = P.nex * P.ney;
  var aeEven = 0.0;
  var accFV = vec2f(0.0);
  var accVKV = 0.0;
  for (var t = lidx; t < 289u; t += 256u) {
    let tx = i32(t % 17u); let ty = i32(t / 17u);
    let own = (tx < 16 || bx + tx == i32(P.nex)) && (ty < 16 || by + ty == i32(P.ney));
    let v = loadNode(bx + tx, by + ty, bz0, own, &accFV);
    suX[t] = v.x; suY[t] = v.y; suZ[t] = v.z;
  }
  workgroupBarrier();
  var curSlot = 0u;
  for (var ez = bz0; ez < bz1; ez++) {
    let nxtSlot = 1u - curSlot;
    let curOff = curSlot * 289u;
    let nxtOff = nxtSlot * 289u;
    let ownZ = (ez + 1 < bz1) || (ez + 1 == i32(P.nez));
    for (var t = lidx; t < 289u; t += 256u) {
      let tx = i32(t % 17u); let ty = i32(t / 17u);
      let own = ownZ && (tx < 16 || bx + tx == i32(P.nex)) && (ty < 16 || by + ty == i32(P.ney));
      let v = loadNode(bx + tx, by + ty, ez + 1, own, &accFV);
      suX[nxtOff + t] = v.x; suY[nxtOff + t] = v.y; suZ[nxtOff + t] = v.z;
    }
    workgroupBarrier();
    if (validXY) {
      let i00 = ly * 17u + lx; let i10 = i00 + 1u; let i01 = i00 + 17u; let i11 = i01 + 1u;
      let se = hadamardEnergy(
        vec3f(suX[curOff+i00], suY[curOff+i00], suZ[curOff+i00]),
        vec3f(suX[curOff+i10], suY[curOff+i10], suZ[curOff+i10]),
        vec3f(suX[curOff+i01], suY[curOff+i01], suZ[curOff+i01]),
        vec3f(suX[curOff+i11], suY[curOff+i11], suZ[curOff+i11]),
        vec3f(suX[nxtOff+i00], suY[nxtOff+i00], suZ[nxtOff+i00]),
        vec3f(suX[nxtOff+i10], suY[nxtOff+i10], suZ[nxtOff+i10]),
        vec3f(suX[nxtOff+i01], suY[nxtOff+i01], suZ[nxtOff+i01]),
        vec3f(suX[nxtOff+i11], suY[nxtOff+i11], suZ[nxtOff+i11]));
      let ep = unpack2x16float(E[(u32(ez) >> 1u) * eSlice + eXY]);
      let Ee = select(ep.x, ep.y, (ez & 1) != 0) * ${E_INV_SCALE};
      let aeVal = Ee * Ee * se * P.invCref;
      let sa = sqrt(max(aeVal, 0.0));
      if ((ez & 1) == 0) {
        aeEven = sa;
      } else {
        AE[(u32(ez) >> 1u) * eSlice + eXY] = pack2f16(aeEven, sa, ${AE_SCALE});
      }
      accVKV += Ee * se;
    }
    workgroupBarrier();
    curSlot = nxtSlot;
  }
  suX[lidx] = accFV.x;
  suZ[lidx] = accFV.y;
  suY[lidx] = accVKV;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lidx < s) { suX[lidx] += suX[lidx + s]; suY[lidx] += suY[lidx + s]; suZ[lidx] += suZ[lidx + s]; }
    workgroupBarrier();
  }
  if (lidx == 0u) {
    let wgIdx = (wid.z * nwg.y + wid.y) * nwg.x + wid.x;
    PART[wgIdx] = vec4f(suX[0], suY[0], suZ[0], 0.0);
  }
}
