// Use the same brick bit for both visits to a node. Only local
// residuals are masked. The smooth correction reaches inactive nodes.
@group(0) @binding(13) var BRICKS: texture_3d<u32>;
fn brickActive(q: vec3u, size: vec3u) -> bool {
  let b = min(q, size - 1u) / 4u;
  let bits = textureLoad(BRICKS, vec3u(b.x >> 5u, b.yz), 0).x;
  return (bits & (1u << (b.x & 31u))) != 0u;
}
