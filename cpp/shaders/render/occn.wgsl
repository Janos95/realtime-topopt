#include "render/opacity.wgsl"
@group(0) @binding(0) var S: texture_3d<f32>;
@group(0) @binding(1) var D: texture_storage_3d<rgba8unorm, write>;
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (any(g >= textureDimensions(D))) { return; }
  let m = vec3i(textureDimensions(S)) - 1; let b = vec3i(g) * 2;
  let c000 = textureLoad(S, min(b, m), 0); let c100 = textureLoad(S, min(b + vec3i(1, 0, 0), m), 0);
  let c010 = textureLoad(S, min(b + vec3i(0, 1, 0), m), 0); let c110 = textureLoad(S, min(b + vec3i(1, 1, 0), m), 0);
  let c001 = textureLoad(S, min(b + vec3i(0, 0, 1), m), 0); let c101 = textureLoad(S, min(b + vec3i(1, 0, 1), m), 0);
  let c011 = textureLoad(S, min(b + vec3i(0, 1, 1), m), 0); let c111 = textureLoad(S, min(b + vec3i(1, 1, 1), m), 0);
  let v = 0.125 * (c000 + c100 + c010 + c110 + c001 + c101 + c011 + c111);
  textureStore(D, g, packOpacity(opacityAt(v), v.a));
}
