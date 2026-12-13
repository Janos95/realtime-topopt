struct LoadU { lo: vec3f, fy: f32, hi: vec3f }
@group(0) @binding(9) var<uniform> L: LoadU;
#if RIBBON
@group(0) @binding(10) var LOAD_TEX: texture_2d<u32>;
#endif

fn loadAt(ix: u32, iy: u32, iz: u32) -> vec3f {
  let p = vec3f(vec3u(ix, iy, iz));
#if RIBBON
  if (any(p < L.lo) || any(p > L.hi)) { return vec3f(0.0); }
  let top = bitcast<f32>(textureLoad(LOAD_TEX, vec2u(ix, iz), 0).r);
  let w = max(0.0, 1.0 - abs(p.y - top));
  return vec3f(0.0, S[162u] * w, 0.0);
#else
  let w = clamp(1.0 + min(p - L.lo, L.hi - p), vec3f(0.0), vec3f(1.0));
  return vec3f(0.0, L.fy * w.y * w.z * w.x, 0.0);
#endif
}
