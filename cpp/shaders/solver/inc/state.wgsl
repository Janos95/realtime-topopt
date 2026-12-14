// Matches SolverDiagnostics in topopt/solver.h. The first eight sums
// are the only values the app reads back for live statistics.
struct Scalars {
  ff: f32, fu: f32, ru: f32, rr: f32,
  volume: f32, perimeter: f32, mass: f32, phase: f32,
  rz: f32, ribbon: f32, previousScale: f32, ray: f32,
  inertia: f32, relaxation: f32, carry: f32, scale: f32,
}
