// Uniform layout shared by all design passes (Field::dpWords).
struct U { nex: u32, ney: u32, nez: u32, n: u32,
           emin: f32, e0: f32, nun: f32, gamn: f32,
           eps: f32, mv: f32, tau: f32, step: f32 };
@group(0) @binding(0) var<uniform> P: U;

// Interpolated stiffness and double-well potential.
fn Ei(x: f32) -> f32 { let t = max(x, 0.0); return P.emin + (t * t) * (P.e0 - P.emin); }

fn dEi(x: f32) -> f32 { let t = max(x, 0.0); return 2.0 * t * (P.e0 - P.emin); }

fn d2Ei(x: f32) -> f32 { return select(0.0, 2.0 * (P.e0 - P.emin), x > 0.0); }

fn psi(x: f32) -> f32 { return x * x * (1.0 - x) * (1.0 - x); }

fn dpsi(x: f32) -> f32 { return 2.0 * x * (1.0 - x) * (1.0 - 2.0 * x); }

#include "solver/inc/mask.wgsl"

// Symmetric diagonal scaling of restriction and interpolation.
// Reduce the coarse move where the material cost is strongly curved.
fn weight(x: f32) -> f32 {
  let g = P.gamn / P.eps;
  let excess = 9.6 * g * x * max(x - 1.0, 0.0) + 8.4 * P.nun * x * x;
  return inverseSqrt(1.0 + excess / (2.0 * (P.nun + g) + 1e-30));
}
