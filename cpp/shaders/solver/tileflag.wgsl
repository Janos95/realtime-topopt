// One texel per workgroup. Clip its halo to the physical domain
// and test the corresponding range of bits in each row of bricks.
struct TileU { cells: vec3u, before: u32, size: vec3u, after: u32 }
@group(0) @binding(0) var<uniform> T: TileU;
@group(0) @binding(1) var D: texture_3d<u32>;
@group(0) @binding(2) var FLAGS: texture_storage_3d<r32uint, write>;

fn occupied(t: vec3u) -> bool {
  let start = t * T.size;
  let lo = min(max(start, vec3u(T.before)) - T.before, T.cells - 1u) / 4u;
  let hi = min(start + T.size - 1u + T.after, T.cells - 1u) / 4u;
  let w0 = lo.x >> 5u;
  let w1 = hi.x >> 5u;
  for (var w = w0; w <= w1; w++) {
    let a = select(0u, lo.x & 31u, w == w0);
    let b = select(31u, hi.x & 31u, w == w1);
    let mask = (0xffffffffu << a) & (0xffffffffu >> (31u - b));
    for (var z = lo.z; z <= hi.z; z++) {
      for (var y = lo.y; y <= hi.y; y++) {
        if ((textureLoad(D, vec3u(w, y, z), 0).x & mask) != 0u) { return true; }
      }
    }
  }
  return false;
}

@compute @workgroup_size(8, 4, 4)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (all(g < textureDimensions(FLAGS))) {
    textureStore(FLAGS, g, vec4u(u32(occupied(g))));
  }
}
