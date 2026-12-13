// Solver kernel family 'padmove'. Flags: MODE (restore | save).
#include "solver/inc/grid.wgsl"
#include "solver/inc/mask.wgsl"

@group(0) @binding(1) var<storage, read_write> PHI: array<f32>;
@group(0) @binding(2) var<storage, read_write> SAVE: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let j = g.x + g.y * nw.x * 256u;
#if MODE == save
  if (PAD.top > 0.0 && j < P.nex * P.nez) {
    let col = (j / P.nex) * P.ney * P.nex + (j % P.nex);
    for (var y = PAD.y1 + 1u; y < P.ney; y++) { PHI[col + y * P.nex] = 0.0; }
  }
#endif
  let x0 = PAD.x0; let x1 = PAD.x1; let y0 = PAD.y0; let y1 = PAD.y1; let z0 = PAD.z0; let z1 = PAD.z1;
  let sx = x1 - x0 + 1u; let sy = y1 - y0 + 1u; let sz = z1 - z0 + 1u;
  if (j >= sx * sy * sz) { return; }
  let ex = x0 + j % sx; let ey = y0 + (j / sx) % sy; let ez = z0 + j / (sx * sy);
  let i = (ez * P.ney + ey) * P.nex + ex;
#if MODE == restore
  PHI[i] = beneath(ey, PHI[i], SAVE[j]);
#else
  SAVE[j] = PHI[i];
  var v = 1.0;
  if (PAD.top > 0.0 && ey == y1) { v = sqrt(PAD.top); }
  if (underside(ey)) { v = covered(PHI[i]); }
  PHI[i] = v;
#endif
}
