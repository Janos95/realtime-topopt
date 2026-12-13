// Retain fine detail under a zero correction. Fade it only where the
// coarse surface moves.
#include "solver/inc/grid.wgsl"
@group(0) @binding(1) var PHIC: texture_3d<f32>;
@group(0) @binding(2) var<storage, read_write> PHI: array<f32>;
@group(0) @binding(3) var<storage, read> ANCHOR: array<f32>;
@group(0) @binding(4) var interp: sampler;

// A logistic interface has log odds proportional to distance in cells.
// Double the log odds across one octave, retaining values outside [0, 1].
fn profile(x: f32) -> f32 {
  let t = clamp(x, 0.0, 1.0);
  let s = 1.0 - t;
  return x + (t * t / (t * t + s * s) - t);
}

fn correct(q: vec3u, size: vec3u) {
  let i = (q.z * size.y + q.y) * size.x + q.x;
  let uv = (vec3f(q) + 0.5) / vec3f(size);
  let p = textureSampleLevel(PHIC, interp, uv, 0.0);
  var free = p;
  if (p.z == 0.0 && p.y > 0.0) {
    // Rounding the two slab depths can leave a fine cell just below
    // the deck with no free parent. Extend the change from below.
    free = textureSampleLevel(PHIC, interp, uv - vec3f(0.0, 2.0 / f32(P.ney), 0.0), 0.0);
  }
  let delta = free.x / max(free.z, 1.e-5);
  let lo = profile(p.y - delta);
  let hi = profile(p.y);
  let dt = hi - lo;
  let bound = select(lo, 1.0 - lo, dt > 0.0);
  let fade = min(1.0, abs(dt) / max(0.25, bound));
  let a = ANCHOR[i];
  // A zero correction must survive reassociation by the shader compiler.
  PHI[i] = select(max(0.0, (a + dt) + fade * (lo - a)), a, free.x == 0.0);
}

@compute @workgroup_size(64, 4)
fn main(@builtin(global_invocation_id) q: vec3u) {
  if (q.x >= P.nex || q.y >= P.ney) { return; }
  let size = vec3u(P.nex, P.ney, P.nez);
  for (var z = 4u * q.z; z < 4u * q.z + 4u; z++) {
    correct(vec3u(q.xy, z), size);
  }
}
