fn nodeMask(p: vec3u) -> vec3f {
  let ms = (P.nx + 7u) >> 3u;
  let w = MASK[(p.z * P.ny + p.y) * ms + (p.x >> 3u)];
  let b = (w >> ((p.x & 7u) * 4u)) & 7u;
  return vec3f(f32(b & 1u), f32((b >> 1u) & 1u), f32((b >> 2u) & 1u));
}
