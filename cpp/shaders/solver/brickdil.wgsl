// Grow occupied bricks by the requested Chebyshev radius.
@group(0) @binding(0) var<uniform> rings: u32;
@group(0) @binding(1) var M: texture_3d<u32>;
@group(0) @binding(2) var D: texture_storage_3d<r32uint, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) q: vec3u) {
  let size = textureDimensions(D);
  if (any(q >= size)) { return; }
  let lo = max(q, vec3u(rings)) - rings;
  let hi = min(q + rings, size - 1u);
  var left = 0u; var center = 0u; var right = 0u;
  for (var z = lo.z; z <= hi.z; z++) {
    for (var y = lo.y; y <= hi.y; y++) {
      center |= textureLoad(M, vec3u(q.x, y, z), 0).x;
      if (q.x > 0u) { left |= textureLoad(M, vec3u(q.x - 1u, y, z), 0).x; }
      if (q.x + 1u < size.x) { right |= textureLoad(M, vec3u(q.x + 1u, y, z), 0).x; }
    }
  }
  var bits = center;
  for (var s = 1u; s <= rings; s++) {
    bits |= (center << s) | (center >> s) | (left >> (32u - s)) | (right << (32u - s));
  }
  textureStore(D, q, vec4u(bits));
}
