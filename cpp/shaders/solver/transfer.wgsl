// Transpose of cell-centered trilinear interpolation, divided by eight.
#include "solver/inc/design.wgsl"
@group(0) @binding(1) var<storage, read> X: array<u32>;
@group(0) @binding(2) var Y: texture_storage_3d<rgba16float, write>;

fn row(x: u32, y: u32, k: u32) -> f32 {
  let n = P.nex >> 1u;
  let slice = n * P.ney;
  let i = k * slice + y * n + x;
  let v = unpack2x16float(X[i]);
  let l = unpack2x16float(X[max(i,slice)-slice]);
  let r = unpack2x16float(X[min(i+slice,P.n/4u-1u)]);
  let lo = select(l.y, v.x, k == 0u);
  let hi = select(r.x, v.y, k+1u == (P.nez >> 1u));
  return 0.375 * (v.x+v.y) + 0.125 * (lo+hi);
}
@compute @workgroup_size(64, 2)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= P.nex / 2u) { return; }
  let y = 2u*g.y;
  let s = row(g.x,y,g.z)+row(g.x,y+1u,g.z);
  let h = row(g.x,max(y,1u)-1u,g.z)+row(g.x,min(y+2u,P.ney-1u),g.z);
  let v = (0.375*s + 0.125*h)*${G_INV_SCALE};
  let c = 2.0 * (P.nun + P.gamn / P.eps) + abs(v) / max(P.tau, 1.e-4) + 1.e-30;
  textureStore(Y,g,vec4f(-v*${D_SCALE}/c,0.,0.,0.));
}
