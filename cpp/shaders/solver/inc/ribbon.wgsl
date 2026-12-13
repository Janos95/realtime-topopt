struct Prim {
  a: vec4f,
  b: vec4f,
  info: vec4u,
};

struct RegionU {
  nex: u32, ney: u32, nez: u32, count: u32,
  h: f32, initOnly: u32, other: vec2u,
  aabbMin: vec4f,
  aabbMax: vec4f,
  prims: array<Prim, 64>,
};
@group(0) @binding(0) var<uniform> R: RegionU;

// Index 64 is outside the primitive array, indicating no ribbon.
struct Column { index: u32, d2: f32, top: f32, bottom: i32 }
fn ribbonAt(px: f32, pz: f32, loadOnly: bool) -> Column {
  var best = 64u;
  var distance = 1e30;
  var height = 0.0;
  var spanX = 1e30;
  var spanY = 0.0;
  var low = 1e30;
  for (var k = 0u; k < R.count; k++) {
    let pr = R.prims[k];
    if (pr.info.x != 2u || (loadOnly && (pr.info.z & 1u) == 0u)) { continue; }
    let dx = pr.b.x - pr.a.x;
    let dz = pr.b.z - pr.a.z;
    let dy = pr.b.y - pr.a.y;
    let len2 = dx * dx + dz * dz;
    var u = 0.0;
    if (len2 > 1e-12) {
      u = clamp(((px - pr.a.x) * dx + (pz - pr.a.z) * dz) / len2, 0.0, 1.0);
    }
    let cx = pr.a.x + u * dx;
    let cz = pr.a.z + u * dz;
    let d2 = (px - cx) * (px - cx) + (pz - cz) * (pz - cz);
    if (d2 < distance) {
      distance = d2;
      best = k;
      height = pr.a.y + u * dy;
    }
    // An ordered bridge follows the same grade across its width, even where
    // the nearest point of a tight bend switches sides.
    if ((pr.info.z & 2u) != 0u && dx > 0.0) {
      let x = clamp(px, pr.a.x, pr.b.x);
      if (abs(x - px) < spanX) {
        spanX = abs(x - px);
        spanY = pr.a.y + (x - pr.a.x) / dx * dy;
      }
      if (!loadOnly && x >= px - R.h && x <= px + R.h) {
        let s = clamp((px - sign(dy) * R.h - pr.a.x) / dx, 0.0, 1.0);
        low = min(low, pr.a.y + s * dy);
      }
    }
  }
  if (best == 64u) { return Column(64u, distance, 0.0, 0); }
  let pr = R.prims[best];
  let span = (pr.info.z & 2u) != 0u && spanX < 1e30;
  let h = select(height, spanY, span) / R.h;
  let thick = max(1.0, round(pr.b.w / R.h));
  let coverage = span && pr.info.y == 1u && thick >= 2.0;
  let top = clamp(select(round(h), h, coverage), thick, f32(R.ney));
  var bottom = i32(round(top) - thick);
  if (span) {
    // At steep grades adjacent columns must still share a full cell.
    let edge = min(top, low / R.h);
    bottom = min(bottom, i32(select(round(edge), floor(edge), coverage)) - 1);
  }
  return Column(best, distance, top, bottom);
}
