// Shared exclusion rule for the gradient, smoothing and design step.
#if MASK == 1
struct PadU { x0: u32, x1: u32, y0: u32, y1: u32, z0: u32, z1: u32, bottom: f32, top: f32 };
@group(0) @binding(8) var<uniform> PAD: PadU;
fn insidePad(x: u32, y: u32, z: u32) -> bool {
  return x >= PAD.x0 && x <= PAD.x1 && y >= PAD.y0 && y <= PAD.y1 && z >= PAD.z0 && z <= PAD.z1;
}
fn underside(y: u32) -> bool {
  return y == PAD.y0 && PAD.bottom > 0.0 && PAD.bottom < 1.0;
}
// Material coverage is phase squared. As a deck moves, recover the
// free part of the mixed layer, including material added by the design.
fn covered(v: f32) -> f32 {
  return max(v, sqrt(mix(v * v, 1.0, PAD.bottom)));
}
fn beneath(y: u32, v: f32, saved: f32) -> f32 {
  if (!underside(y) || v == covered(saved)) { return saved; }
  if (v >= 1.0) { return v; }
  return sqrt(max(0.0, (v * v - PAD.bottom) / (1.0 - PAD.bottom)));
}
#elif MASK == 2
#include "solver/inc/region.wgsl"
@group(0) @binding(8) var<storage, read> REG: array<u32>;
#endif
fn inPad(ex: u32, ey: u32, ez: u32) -> bool {
#if MASK == 1
  return (PAD.top > 0.0 && ey > PAD.y1) || (insidePad(ex, ey, ez) && !underside(ey));
#elif MASK == 2
  return inRegion(&REG, vec3u(ex, ey, ez), P.nex, P.ney);
#else
  return false;
#endif
}
