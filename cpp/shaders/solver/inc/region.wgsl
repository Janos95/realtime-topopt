// One bit per cell. A thread in regupd owns a vertical run of 32 cells.
fn regionWord(p: vec3u, nx: u32, ny: u32) -> u32 {
  return (p.z * ((ny + 31u) >> 5u) + (p.y >> 5u)) * nx + p.x;
}

fn inRegion(mask: ptr<storage, array<u32>, read>, p: vec3u, nx: u32, ny: u32) -> bool {
  return ((*mask)[regionWord(p, nx, ny)] & (1u << (p.y & 31u))) != 0u;
}
