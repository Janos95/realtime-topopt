// Reuse each ribbon projection for the whole vertical run. Adjacent
// threads write adjacent columns, including at the edges of a partial tile.
#include "solver/inc/region.wgsl"
#include "solver/inc/ribbon.wgsl"
// RegionPass in solver.cpp. An initial prescribed region covers void.
@group(0) @binding(0) var<uniform> mode: u32;
@group(0) @binding(1) var<storage, read_write> PHI: array<f32>;
@group(0) @binding(2) var<storage, read_write> PHISAVE: array<f32>;
@group(0) @binding(3) var<storage, read_write> REG: array<u32>;

// Mask of the cells within the half-open integer interval [lo, hi).
fn span(lo: i32, hi: i32, y: i32) -> u32 {
  let a = max(0, lo - y);
  let b = min(32, hi - y);
  if (a >= b) { return 0u; }
  return (0xffffffffu << u32(a)) & (0xffffffffu >> u32(32 - b));
}

// The first cell center above a height. The lower box face is inclusive.
fn cut(h: f32, upper: bool) -> i32 {
  let i = clamp(i32(h / R.h), -1, i32(R.ney));
  let c = (f32(i) + 0.5) * R.h;
  return i + i32(c < h || (upper && c == h));
}

fn bits(pr: Prim, p: vec2f, y: i32) -> u32 {
  if (pr.info.x == 1u) {
    if (any(p < pr.a.xz) || any(p > pr.b.xz)) { return 0u; }
    return span(cut(pr.a.y, false), cut(pr.b.y, true), y);
  }
  // A sphere is the zero-length capsule (the host repeats a).
  let ab = pr.b.xyz - pr.a.xyz;
  let len2 = dot(ab, ab);
  // A horizontal capsule or a sphere cuts a single vertical interval.
  // Solve it once per column, including the bores of the robot link.
  if (ab.y == 0.0) {
    let ap = p - pr.a.xz;
    let t = clamp(dot(ap, ab.xz) / max(len2, 1.e-12), 0.0, 1.0);
    let d = ap - t * ab.xz;
    let h2 = pr.a.w * pr.a.w - dot(d, d);
    if (h2 < 0.0) { return 0u; }
    let h = sqrt(h2);
    return span(cut(pr.a.y - h, false), cut(pr.a.y + h, true), y);
  }
  var word = 0u;
  for (var j = 0; j < min(32, i32(R.ney) - y); j++) {
    let cy = min((f32(y + j) + 0.5) * R.h, 1.0);
    let point = vec3f(p.x, cy, p.y);
    var t = 0.0;
    if (len2 > 1.e-12) { t = clamp(dot(point - pr.a.xyz, ab) / len2, 0., 1.); }
    let d = point - (pr.a.xyz + t * ab);
    if (dot(d, d) <= pr.a.w * pr.a.w) { word |= 1u << u32(j); }
  }
  return word;
}

@compute @workgroup_size(32, 1, 4)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= R.nex || g.z >= R.nez) { return; }
  let p = (vec2f(g.xz) + 0.5) * R.h;
  let col = ribbonAt(p.x, p.y, false);
  var prims = R.other;
  if (col.index < 64u) { prims[col.index >> 5u] |= 1u << (col.index & 31u); }
  for (var y = 0; y < i32(R.ney); y += 32) {
    let i = regionWord(vec3u(g.x, u32(y), g.z), R.nex, R.ney);
    let old = REG[i];
    var occupied = 0u;
    var solid = 0u;
    var partial = 0u;
    // Apply the non-ribbon primitives and the nearest ribbon in order.
    var m = prims;
    while (any(m != vec2u(0u))) {
      let j = select(1u, 0u, m.x != 0u);
      let k = 32u * j + firstTrailingBit(m[j]);
      m[j] &= m[j] - 1u;
      let pr = R.prims[k];
      var h = 0u;
      if (k == col.index) {
        let hw = pr.a.w;
        let extra = pr.info.w;
        let width = hw * select(1., 0.001 * f32(extra >> 16u), extra >= 65536u);
        let top = i32(round(col.top));
        if (col.d2 <= width*width) {
          let room = span(top, top + i32(extra & 65535u), y);
          occupied |= room;
          solid &= ~room;
        }
        if (col.d2 <= hw*hw) {
          h = span(col.bottom, i32(ceil(col.top)), y);
          if (pr.info.y == 1u) { partial = h; }
        }
      } else {
        h = bits(pr, p, y);
        partial &= ~h;
      }
      occupied = select(occupied | h, occupied & ~h, pr.info.y == 0u);
      solid = select(solid & ~h, solid | h, pr.info.y == 1u);
    }
    occupied &= span(0, i32(R.ney), y);
    if (old != occupied) { REG[i] = occupied; }
    var cells = occupied | select(0u, old, mode == 0u);
    while (cells != 0u) {
      let j = firstTrailingBit(cells);
      let b = 1u << j;
      let iy = u32(y) + j;
      let idx = (g.z * R.ney + iy) * R.nex + g.x;
      if ((occupied & b) != 0u) {
        if (mode == 1u) { PHISAVE[idx] = 0.0; }
        else if ((old & b) == 0u || mode == 2u) { PHISAVE[idx] = PHI[idx]; }
        PHI[idx] = select(f32((solid & b) != 0u), sqrt(min(1.0, max(0., col.top - f32(iy)))), (partial & b) != 0u);
      } else {
        PHI[idx] = PHISAVE[idx];
      }
      cells &= cells - 1u;
    }
  }
}
