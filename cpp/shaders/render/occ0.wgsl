// Average opacity and phase over 2x2x2 blocks. Phase in alpha supplies
// smooth normals. All further levels use the same averaging rule.
#include "render/prep_head.wgsl"
#include "render/opacity.wgsl"
@group(0) @binding(1) var<storage, read> V: array<u32>;
@group(0) @binding(2) var D: texture_storage_3d<rgba8unorm, write>;
struct O { sigma: f32, power: f32, a: f32, b: f32 };
@group(0) @binding(3) var<uniform> Q: O;
fn cells(x: u32, y: u32, z: u32) -> vec4f { // phi of the 4 cells of word x in row (y, z)
  let w = V[(min(z, U.nz - 1u) * U.ny + min(y, U.ny - 1u)) * U.rowWords + x];
  return vec4f((vec4u(w) >> vec4u(0u, 8u, 16u, 24u)) & vec4u(255u)) / 255.0;
}
fn opacity(ph: vec4f) -> vec4f { return 1.0 - exp(-Q.sigma * pow(ph, vec4f(Q.power))); }
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) g: vec3u) { // one word in x (two voxels), one voxel in y and z
  if (g.x * 4u >= U.nx || g.y * 2u >= U.ny || g.z * 2u >= U.nz) { return; }
  let pa = cells(g.x, 2u * g.y, 2u * g.z); let pb = cells(g.x, 2u * g.y + 1u, 2u * g.z);
  let pc = cells(g.x, 2u * g.y, 2u * g.z + 1u); let pe = cells(g.x, 2u * g.y + 1u, 2u * g.z + 1u);
  let o = opacity(pa) + opacity(pb) + opacity(pc) + opacity(pe);
  let ph = pa + pb + pc + pe;
  let cover = 0.125 * (o.xz + o.yw);
  let mean = 0.125 * (ph.xz + ph.yw);
  for (var k = 0u; k < 2u; k++) {
    textureStore(D, vec3u(2u * g.x + k, g.y, g.z), packOpacity(cover[k], mean[k]));
  }
}
