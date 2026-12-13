struct U { nex: u32, ney: u32, nez: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> PHIF: array<f32>;
#if DOWN
@group(0) @binding(2) var<storage, read_write> PHI: array<f32>;
@group(0) @binding(4) var<storage, read_write> BASE: array<f32>;
@group(0) @binding(5) var<storage, read_write> ANCHOR: array<f32>;
#else
@group(0) @binding(2) var DELTA: texture_storage_3d<rgba16float, write>;
@group(0) @binding(4) var<storage, read> BASE: array<f32>;
#endif
#include "solver/inc/mask.wgsl"

#if DOWN
#if MASK != 0
@group(0) @binding(3) var<storage, read> SAVE: array<f32>;
#endif
fn fineAt(x: u32, y: u32, z: u32) -> f32 {
  let i = (z * P.ney + y) * P.nex + x;
#if MASK == 1
  if (insidePad(x, y, z)) {
    let sx = PAD.x1 - PAD.x0 + 1u; let sy = PAD.y1 - PAD.y0 + 1u;
    let t = SAVE[(x - PAD.x0) + ((y - PAD.y0) + (z - PAD.z0) * sy) * sx];
    return beneath(y, PHIF[i], t);
  }
#elif MASK == 2
  if (inPad(x, y, z)) { return SAVE[i]; }
#endif
  return PHIF[i];
}
#endif

@compute @workgroup_size(64, 4, 1)
fn main(@builtin(global_invocation_id) q: vec3u) {
#if DOWN
  let size = vec3u(P.nex, P.ney, P.nez) / 2u;
#else
  let size = vec3u(P.nex, P.ney, P.nez);
#endif
  if (any(q >= size)) { return; }
  let i = (q.z * size.y + q.y) * size.x + q.x;
#if DOWN
  let base = 2u * q;
  var sum = 0.0;
  for (var j = 0u; j < 8u; j++) {
    let p = base + vec3u(j & 1u, (j >> 1u) & 1u, j >> 2u);
    let f = fineAt(p.x, p.y, p.z);
    ANCHOR[(p.z * P.ney + p.y) * P.nex + p.x] = f;
    sum += f;
  }
  let avg = 0.125 * sum;
  PHI[i] = avg;
  BASE[i] = avg;
#else
  // Only free cells contribute to the correction. Include prescribed
  // material in the surface profile so struts meet the underside.
  let w = select(1.0, 0.0, inPad(q.x, q.y, q.z));
  let v = PHIF[i];
  var d = v - BASE[i];
#if MASK == 1
  if (underside(q.y) && insidePad(q.x, q.y, q.z)) {
    d = beneath(q.y, v, BASE[i]) - BASE[i];
  }
#endif
  textureStore(DELTA, q, vec4f(d * w, v, w, 0.0));
#endif
}
