// Reuse each ribbon projection for the whole vertical run. Adjacent
// threads write adjacent columns, including at the edges of a partial tile.
#include "solver/inc/region.wgsl"
#include "solver/inc/ribbon.wgsl"
@group(0) @binding(1) var<storage, read_write> PHI: array<f32>;
@group(0) @binding(2) var<storage, read_write> PHISAVE: array<f32>;
@group(0) @binding(3) var<storage, read_write> REG: array<u32>;

fn hit(pr: Prim, p: vec3f) -> bool {
  let kind = pr.info.x;
  if (kind == 1u) {
    return all(p >= pr.a.xyz) && all(p <= pr.b.xyz);
  } else if (kind == 3u) {
    let ab = pr.b.xyz - pr.a.xyz;
    let len2 = dot(ab, ab);
    var u = 0.0;
    if (len2 > 1e-12) { u = clamp(dot(p - pr.a.xyz, ab) / len2, 0.0, 1.0); }
    let q = p - (pr.a.xyz + u * ab);
    return dot(q, q) <= pr.a.w * pr.a.w;
  } else if (kind == 4u) {
    let q = p - pr.a.xyz;
    return dot(q, q) <= pr.a.w * pr.a.w;
  }
  return false;
}

// Role 0 explicitly frees a cell. A miss must still test earlier primitives.
const MISS = 3u;
struct Cell { code: u32, phase: f32 }
fn ribbonCell(col: Column, ey: u32) -> Cell {
  if (col.index < 64u) {
    let pr = R.prims[col.index];
    let hw = pr.a.w;
    let depth = col.top - f32(ey);
    if (col.d2 <= hw * hw && depth > 0.0 && i32(ey) >= col.bottom) {
      let role = pr.info.y;
      return Cell(role, select(0.0, sqrt(min(1.0, depth)), role == 1u));
    }
    let hr = f32(pr.info.w & 0xffffu);
    if (f32(ey) >= round(col.top) && f32(ey) < round(col.top) + hr) {
      let frac = pr.info.w >> 16u;
      let hrWidth = hw * select(1.0, f32(frac) * 0.001, frac > 0u);
      if (col.d2 <= hrWidth * hrWidth) { return Cell(2u, 0.0); }
    }
  }
  return Cell(MISS, 0.0);
}

@compute @workgroup_size(32, 1, 4)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= R.nex || g.z >= R.nez) { return; }
  let base = g.y * 32u;
  let word = regionWord(vec3u(g.x, base, g.z), R.nex, R.ney);
  let oldWord = REG[word];
  let px = (f32(g.x) + 0.5) * R.h;
  let pz = (f32(g.z) + 0.5) * R.h;
  let inside = R.count > 0u && px >= R.aabbMin.x && px <= R.aabbMax.x &&
    pz >= R.aabbMin.z && pz <= R.aabbMax.z &&
    (f32(base) + 31.5) * R.h >= R.aabbMin.y && (f32(base) + 0.5) * R.h <= R.aabbMax.y;
  if (!inside && oldWord == 0u) { return; }
  var column = Column(64u, 1e30, 0.0, 0);
  var mask = vec2u(0u);
  if (inside) {
    column = ribbonAt(px, pz, false);
    mask = R.other;
  }
  var newWord = 0u;
  for (var c = 0u; c < min(32u, R.ney - base); c++) {
    let ey = base + c;
    let point = vec3f(px, (f32(ey) + 0.5) * R.h, pz);
    var cell = ribbonCell(column, ey);
    // Later primitives win. Check potential overrides in reverse order.
    var m = mask;
    while (any(m != vec2u(0u))) {
      let j = select(0u, 1u, m.y != 0u);
      let bit = firstLeadingBit(m[j]);
      let k = (j << 5u) + bit;
      if (cell.code != MISS && k < column.index) { break; }
      let pr = R.prims[k];
      if (hit(pr, point)) {
        cell = Cell(pr.info.y, select(0.0, 1.0, pr.info.y == 1u));
        break;
      }
      m[j] ^= 1u << bit;
    }
    let bit = 1u << c;
    let wasFixed = (oldWord & bit) != 0u;
    let idx = (g.z * R.ney + ey) * R.nex + g.x;
    if (cell.code != MISS && cell.code != 0u) {
      newWord |= bit;
      if (R.initOnly == 1u) { PHISAVE[idx] = 0.0; }
      else if (!wasFixed || R.initOnly == 2u) { PHISAVE[idx] = PHI[idx]; }
      PHI[idx] = cell.phase;
    } else if (wasFixed && R.initOnly == 0u) {
      PHI[idx] = PHISAVE[idx];
    }
  }
  if (newWord != oldWord) { REG[word] = newWord; }
}
