#include "solver/inc/work.wgsl"
#include "solver/inc/state.wgsl"
#include "solver/inc/grid.wgsl"
#include "solver/inc/constitutive.wgsl"
#include "solver/inc/mask.wgsl"
#if STATE
@group(0) @binding(2) var<storage, read> STATE_U: array<Work>;
@group(0) @binding(6) var<storage, read_write> V: array<Work>;
#endif
@group(0) @binding(1) var<storage, read> LAG: array<u32>;
@group(0) @binding(4) var<uniform> S: Scalars;
@group(0) @binding(3) var D: texture_3d<f32>;
@group(0) @binding(9) var linear: sampler;
@group(0) @binding(5) var<storage, read_write> PHIOUT: array<f32>;
#if SPARSE
#include "solver/inc/active.wgsl"
#endif
// Apply the root design correction and relax its local error.
// On a coupled sweep also store the local part of the displacement.
// Each group spans exactly one brick in y and z.
@compute @workgroup_size(32, 4)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let x = id.x;
  let y = id.y;
  let z0 = 4u * id.z;
  let size = vec3u(P.nex, P.ney, P.nez);
  if (x >= P.nx || y >= P.ny) { return; }
#if SPARSE
  if (P.invCref > 0.0 && !brickActive(vec3u(x, y, z0), size)) { return; }
#endif
  for (var z = z0; z < min(z0 + 4u, P.nz); z++) {
#if STATE
    let j = x + P.nx * (y + P.ny * z);
    V[j] = STATE_U[j];
#endif
    if (P.designStep <= 0.0 || x == P.nex || y == P.ney || z == P.nez || inPad(x, y, z)) { continue; }
    let i = x + P.nex * (y + P.ney * z);
    let uv = (vec3f(f32(x), f32(y), f32(z)) + 0.5) / vec3f(size);
    let d = textureSampleLevel(D, linear, uv, 0.0).x;
    let q = P.surface * P.eps;
    let well = P.surface / P.eps;
    let old = PHIOUT[i];
    let t = unpack2x16unorm(LAG[i]);
    let m = t / max(1. - t, vec2f(1. / 65535.));
    let M = P.volume + q + 1.e-20;
    let a = m.x * m.x;
    let stress2 = S.ray * S.ray * a * a * M;
    let offset = (6.*q + 8.*P.volume)*old - 6.*M*m.y;
    let p = old + clamp(d, -P.moveLimit, P.moveLimit);
    let lap = (q + 8.0 * P.volume) * (p - old);
    let e = Ei(p);
    let k = stress2 / (e * e);
    let g = offset - k * dEi(p) + well * dpsi(p) + lap;
    // This upper curvature stays continuous when the trial
    // reaches void, where the modulus becomes constant.
    let h = 6.0 * (P.e0 - P.emin) * k + 8.0 * P.volume + well * (2.0 + 12.0 * max(0.0, p * (p - 1.0))) + 12.0 * q + 1.e-30;
    var next = mix(old, p + clamp(-g / h, -P.moveLimit, P.moveLimit), S.relaxation);
#if MASK == 1
    if (underside(y) && insidePad(x, y, z)) {
      next = max(sqrt(PAD.bottom), mix(next, old, PAD.bottom));
    }
#endif
    next = max(0.0, next);
    PHIOUT[i] = next;
  }
}
