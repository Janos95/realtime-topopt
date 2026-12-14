// Interpolated stiffness and double-well potential.
fn Ei(x: f32) -> f32 { let t = max(x, 0.0); return P.emin + (t * t) * (P.e0 - P.emin); }

fn dEi(x: f32) -> f32 { let t = max(x, 0.0); return 2.0 * t * (P.e0 - P.emin); }

fn psi(x: f32) -> f32 { return x * x * (1.0 - x) * (1.0 - x); }

fn dpsi(x: f32) -> f32 { return 2.0 * x * (1.0 - x) * (1.0 - 2.0 * x); }

// Proximal curvature for a coarse change, including a soft move
// limit. Identical on descent (predictor) and ascent (corrector).
fn stiffness(x: f32, g: f32) -> f32 {
  let well = P.surface / P.eps;
  let h = 2.0 * (P.volume + well) + 6.0 * P.volume * x * x + 12.0 * well * x * max(x - 1.0, 0.0)
          + abs(g) / max(P.softMoveLimit, 1.e-4);
  return max(h, 3.0 * P.designStep * P.volume) + 1.e-30;
}

// Keep at least a tenth of the solid contribution to the tangent
// modulus E(x) + E'(x) d. The true convex modulus is at least this big.
fn positiveStep(x: f32, d: f32) -> f32 { return max(-0.45 * x, d); }

fn predictor(x: f32, g: f32, omega: f32) -> f32 {
  return positiveStep(x, -0.3 * P.designStep * omega * g / stiffness(x, g));
}
