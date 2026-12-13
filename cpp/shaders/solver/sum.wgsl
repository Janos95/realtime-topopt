#include "solver/inc/state.wgsl"
// One workgroup completes both reductions from the root sweep.
// The ribbon load uses only the first stream.
struct U { groups: u32, load: u32, volume: f32 }
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> PART: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> S: Scalars;
var<workgroup> state: array<vec4f, 256>;
var<workgroup> design: array<vec4f, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
  var u = vec4f(0.0);
  var d = vec4f(0.0);
  for (var i = lid; i < P.groups; i += 256u) {
    u += PART[i];
    if (P.load == 0u) { d += PART[i + P.groups]; }
  }
  state[lid] = u;
  design[lid] = d;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) {
      state[lid] += state[lid + s];
      design[lid] += design[lid + s];
    }
    workgroupBarrier();
  }
  if (lid != 0u) { return; }
  let a = state[0];
  if (P.load != 0u) {
    S.ribbon = select(0.0, -a.y / a.x, a.x > 0.0);
    return;
  }
  let b = design[0];
  let old = S.scale;
  let fu = a.x * old;
  let ku = a.y * old * old;
  S.rz = b.x * old * old;
  S.ff = a.z;
  S.fu = fu;
  S.ru = fu - ku;
  S.rr = a.w * old * old;
  S.volume = P.volume * b.z;
  S.perimeter = b.y;
  S.mass = b.z;
  S.phase = b.w;
  // Measure both the local imbalance and the global error along
  // the displacement. A uniform change in stiffness can have a small
  // Jacobi correction even when the work is far out of balance.
  let ratio = select(1.0, fu / ku, fu > 0.0 && ku > 0.0);
  let ray = 1.0 - 1.0 / max(0.01, ratio);
  let defect = S.rz / max(fu * fu / (ku + 1.e-30), 1.e-30) + 0.0625 * ray * ray;
  let omega = min(S.relaxation + 1.0 / 64.0, 1.0 / (1.0 + 16.0 * sqrt(max(0.0, defect))));
  // When the state is uncertain, favor its optimal amplitude over
  // moving material. Near equilibrium the cycle already adjusts both.
  S.previousScale = old;
  S.ray = ratio;
  S.scale = clamp(old * mix(ratio, 1.0, omega), 0.02, 500.0);
  // A load edit or change of depth cleared the previous increment.
  S.carry = S.inertia;
  S.inertia = 0.5 * omega;
  S.relaxation = omega;
}
