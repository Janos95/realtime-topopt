// Reduce one vec4 per workgroup. The destination selects which scalars
// to update, shared with Field::sum and the diagnostics.
struct U { groups: u32, slot: u32, totalF: f32 }
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> PART: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> S: array<f32>;
var<workgroup> sums: array<vec4f, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
  var acc = vec4f(0.0);
  for (var i = lid; i < P.groups; i += 256u) { acc += PART[i]; }
  sums[lid] = acc;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) { sums[lid] += sums[lid + s]; }
    workgroupBarrier();
  }
  if (lid != 0u) { return; }
  let a = sums[0];
  if (P.slot == 0u) {
    let scale = S[167];
    S[0] = a.x * scale * scale;
    S[130] = a.y * scale * scale;
  } else if (P.slot == 127u) {
    // Minimize potential energy along the current displacement. Apply
    // the scale lazily to u and its square to the stored stress energy.
    let old = S[167];
    S[167] = clamp(old * a.x / max(a.y, 1.e-30), 0.02, 500.0);
    let c = S[167] / old;
    S[163] = c * c;
    // Reduce relaxation when the state is changing quickly. The
    // history term decays faster to avoid overshooting a moving target.
    S[166] *= 0.82;
    let defect = abs(S[0]) / max(c * a.x, 1.e-30);
    let omega = 1.0 / (sqrt(1.0 + 62.0 * defect) + S[166]);
    let w2 = omega * omega;
    S[164] = max(0.25, 0.8 * w2 * w2);
    S[165] = omega;
    S[127] = a.z;  // f.f
    S[128] = c * a.x;  // f.u
    S[129] = c * (a.x - c * a.y);  // r.u
  } else if (P.slot == 162u) {
    S[162] = select(0.0, -P.totalF / a.x, a.x > 0.0);
  } else {
    for (var i = 0u; i < 4u; i++) { S[P.slot + i] = a[i]; }
  }
}
