#if RIBBON
@group(0) @binding(10) var LOAD_TEX: texture_2d<u32>;
#else
struct LoadU { lo: vec3f, fy: f32, hi: vec3f, planeFy: f32 }
@group(0) @binding(9) var<uniform> L: LoadU;
#endif

fn loadAt(ix: u32, iy: u32, iz: u32) -> vec3f {
#if RIBBON
  // An unloaded column has top = -1, giving zero weight for every node.
  let top = bitcast<f32>(textureLoad(LOAD_TEX, vec2u(ix, iz), 0).r);
  let w = max(0.0, 1.0 - abs(f32(iy) - top));
  return vec3f(0.0, S.ribbon * w, 0.0);
#else
  let p = vec3f(vec3u(ix, iy, iz));
  let w = clamp(1.0 + min(p - L.lo, L.hi - p), vec3f(0.0), vec3f(1.0));
  return vec3f(0.0, L.fy * w.y * w.z * w.x + L.planeFy * w.y, 0.0);
#endif
}
