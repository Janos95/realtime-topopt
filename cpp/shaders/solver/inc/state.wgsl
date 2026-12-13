// Preserve the scalarSlots() diagnostic layout. The host reads only
// the eight contiguous sums from ff through phase (slots 127–134).
struct Scalars {
  @size(127 * 4) rz: f32,
  ff: f32, fu: f32, ru: f32, rr: f32,
  volume: f32, perimeter: f32, mass: f32,
  @size(28 * 4) phase: f32,
  ribbon: f32, previousScale: f32,
  inertia: f32, relaxation: f32, carry: f32, scale: f32, ray: f32,
}
