// Trilinear interpolation in the nodal basis. For an even
// coordinate both samples coincide, including at the far boundary.
fn prolong(g: vec3u, nx: u32, ny: u32) -> vec3f {
  let b = g / 2u;
  let k = g & vec3u(1u);
  let i = b.x + nx * (b.y + ny * b.z);
  let dx = k.x;
  let dy = k.y * nx;
  let dz = k.z * nx * ny;
  let lo = (parent(i) + parent(i + dx)) + (parent(i + dy) + parent(i + dy + dx));
  if (dz == 0u) { return 0.25 * lo; }
  let hi = (parent(i + dz) + parent(i + dz + dx)) + (parent(i + dz + dy) + parent(i + dz + dy + dx));
  return (lo + hi) * 0.125;
}
