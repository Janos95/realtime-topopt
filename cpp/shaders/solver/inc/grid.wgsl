// Field::params, with element and node counts for this level,
// node counts for the child, and cell size relative to the cycle root.
struct Grid {
  nex: u32, ney: u32, nez: u32, nx: u32,
  ny: u32, nz: u32,
  cx: u32, cy: u32, cz: u32, factor: u32,
  emin: f32, e0: f32, volume: f32, surface: f32,
  eps: f32, moveLimit: f32, softMoveLimit: f32, designStep: f32,
  invCref: f32, omega: f32,
}
@group(0) @binding(0) var<uniform> P: Grid;

// The inner levels store eight planes. Displacement U occupies
// planes 0–2, its defect 3–5, phase and its defect 6–7. The material
// fields use the lower corner of each cell, at the same node stride.
fn count() -> u32 { return P.nx * P.ny * P.nz; }
fn parents() -> u32 { return P.cx * P.cy * P.cz; }
