#include "solver/inc/state.wgsl"
#include "solver/inc/work.wgsl"
#include "solver/inc/grid.wgsl"
// Block Jacobi on the tangent modulus. Start the returning sweep
// from the interpolated coarse correction and the leaf from zero.
#include "solver/inc/constitutive.wgsl"
@group(0) @binding(8) var<uniform> S: Scalars;
@group(0) @binding(1) var<storage, read> X: array<Work>;
@group(0) @binding(5) var<storage, read_write> Y: array<Work>;
@group(0) @binding(3) var<storage, read> MODEL: array<f32>;
@group(0) @binding(4) var<storage, read> MASK: array<u32>;
#if PROLONG
@group(0) @binding(6) var<storage, read> XC: array<Work>;
#endif
#include "solver/inc/node.wgsl"
#include "solver/inc/element.wgsl"
#if PROLONG
fn parent(i: u32) -> vec3f { return expand(XC[i]); }
#include "solver/inc/prolong.wgsl"
@group(0) @binding(7) var DELTA: texture_storage_3d<rgba16float, write>;
#if INHERIT
@group(0) @binding(9) var PARENT: texture_3d<f32>;
@group(0) @binding(10) var interp: sampler;
#endif
#if INERTIA
// The fourth component holds the last increment, leaving
// the displacement itself in single precision.
@group(0) @binding(11) var<storage, read_write> LOW: array<vec4u>;

fn history(u: vec3f) -> u32 {
  let v = abs(u);
  let s = (bitcast<u32>(max(1.e-30, max(v.x, max(v.y, v.z)))) & 0x7f800000u) + 0x800000u;
  let a = u * bitcast<f32>(0x7f000000u - s);
  return pack4x8snorm(vec4f(a, 0.)) | (s << 1u);
}
#endif
const RELAX = 2.0 / 3.0;

// Relax the design at the interpolated displacement. Include the
// change in material in the force residual of the very same sweep.
fn design(q: vec3u, j: u32, x: f32, r: f32, b: f32, dlo: mat4x3f, dhi: mat4x3f, force: ptr<function, Element>) -> f32 {
  if (P.designStep <= 0.0 || (r == 0.0 && x == 0.0)) { return 0.; }
  var lo0: mat4x3f;
  var hi0: mat4x3f;
  for (var a = 0u; a < 4u; a++) {
    let k = j + (a & 1u) + P.nx * (a >> 1u);
    let l = k + P.nx * P.ny;
    lo0[a] = read3(&MODEL, k, count());
    hi0[a] = read3(&MODEL, l, count());
  }
  // For two equilibria the compliance difference is
  // -sum((E1-E0) u0' k u1). Add just the change in work u0' k du
  // to the restricted derivative, avoiding cancellation for small du.
  let scale = S.previousScale * S.previousScale * P.invCref / f32(P.factor * P.factor);
  let f = apply(lo0, hi0, 1.);
  *force = f;
  let h0 = max(0.0, scale * work(f, lo0, hi0));
  let a = dEi(x);
  let g = r - a * ((S.ray - 1.) * h0 + S.ray * scale * RELAX * work(f, dlo, dhi));
  let lambda = stiffness(x, r) / max(P.designStep, 1.e-4);
  var d = b;
  let h = a * a * h0 / (Ei(x) + a * d);
#if INHERIT
  let uv = (vec3f(q) + 0.5) / vec3f(f32(P.nex), f32(P.ney), f32(P.nez));
  d += textureSampleLevel(PARENT, interp, uv, 0.0).x;
#endif
  return positiveStep(x, (h * d - g) / (lambda + h));
}

#endif
fn loadNode(q: vec3i) -> vec3f {
  let g = vec3u(q);
  if (any(g >= vec3u(P.nx, P.ny, P.nz))) { return vec3f(0); }
#if PROLONG
  return prolong(g, P.cx, P.cy);
#elif ZERO
  return vec3f(0.0);
#else
  return expand(X[(g.z * P.ny + g.y) * P.nx + g.x]);
#endif
}

#include "solver/inc/layer.wgsl"
@compute @workgroup_size(W, H)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let lx = lid.x; let ly = lid.y; let lidx = ly * W + lx;

  let bx = i32(wid.x * (W - 1u)); let by = i32(wid.y * (H - 1u));
  let bz0 = i32(wid.z * 8u); let bz1 = min(bz0 + 8, i32(P.nz));
  let ex = bx - 1 + i32(lx); let ey = by - 1 + i32(ly);
  let validXY = (ex >= 0 && ex < i32(P.nex) && ey >= 0 && ey < i32(P.ney));
  var u: mat4x3f;
  var p: mat4x3f;
  var prevE = 0.0;
  for (var ez = bz0 - 2; ez < bz1; ez++) {
    let upper = readLayer(lidx, vec3i(bx - 1, by - 1, ez + 1));
    var curE = 0.0;
    var f = Element();  // No element above the last node. Reset on every layer.
    if (validXY && ez >= bz0 - 1 && ez >= 0 && ez < i32(P.nez)) {
      let i = u32(ex) + P.nx * (u32(ey) + P.ny * u32(ez));
      let x = MODEL[i + 6u * count()];
      let r = MODEL[i + 7u * count()];
      let d = predictor(x, r, S.relaxation);
#if PROLONG
      let q = vec3u(u32(ex), u32(ey), u32(ez));
      var base = Element();
      let y = design(q, i, x, r, d, u, upper, &base);
      if (ez >= bz0 && lx >= 1u && ly >= 1u) { textureStore(DELTA, q, vec4f(y, 0., 0., 0.)); }
      // Use the original restricted right-hand side. Subtract the
      // whole predicted force change here, at the midpoint.
      let dm = f32(P.factor) * dEi(x) * 0.5 * (y + d);
      curE = f32(P.factor) * Ei(x) + dm;
      f = apply(u, upper, curE);
      f.lo += dm * base.lo;
      f.hi += dm * base.hi;
#else
      curE = f32(P.factor) * Ei(x);
      f = apply(u, upper, curE);
#endif
    }
    if (ez >= bz0) {
      scatter(lidx, f, p, curE, prevE, 0.);
      if (lx >= 1u && ly >= 1u) {
        let ox = bx + i32(lx - 1u); let oy = by + i32(ly - 1u);
        if (ox < i32(P.nx) && oy < i32(P.ny)) {
          let a = gather(lidx, f.lo[0] + p[0]);
          let i = (u32(ez) * P.ny + u32(oy)) * P.nx + u32(ox);
          let m = nodeMask(&MASK, u32(ox), u32(oy), u32(ez), P.nx, P.ny);
          let rhs = read3(&MODEL, i + 3u * count(), count());
          let delta = P.omega * jacobi(lidx, curE, prevE, rhs - a, m);
          let u_new = (u[0] + delta) * m;
#if INERTIA
          let z = LOW[i];
          let last = unpack4x8snorm(z.w).xyz * bitcast<f32>((z.w >> 1u) & 0x7f800000u);
          let step = u_new + S.carry * last * m;
          LOW[i] = vec4u(bitcast<vec3u>(bitcast<vec3f>(z.xyz) + RELAX * step), history(step));
#else
          Y[i] = compress(u_new);
#endif
        }
      }
    }
    workgroupBarrier();
    u = upper;
    p = f.hi;
    prevE = curE;
  }
}
