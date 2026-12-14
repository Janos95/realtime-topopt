#include "solver/inc/state.wgsl"
#include "solver/inc/work.wgsl"
// Restrict the residual by the transpose of nodal interpolation.
// The root assembles the physical load, takes a local Jacobi step and
// records the design stencil. On the inner levels we start at Iu and
// adjust the two restricted defects for the material predictor.
#include "solver/inc/grid.wgsl"
#include "solver/inc/constitutive.wgsl"
#if TOP
@group(0) @binding(1) var<storage, read> V: array<Work>;
@group(0) @binding(2) var<storage, read_write> NEXT: array<Work>;
@group(0) @binding(3) var<storage, read> PHI: array<f32>;
@group(0) @binding(5) var<storage, read_write> LAG: array<u32>;
fn partial(j: u32, v: vec4f) {
  let i = P.nex * P.ney * P.nez + 4u * j;
  let b = bitcast<vec4u>(v);
  LAG[i] = b.x; LAG[i + 1u] = b.y; LAG[i + 2u] = b.z; LAG[i + 3u] = b.w;
}
#include "solver/inc/implicit.wgsl"
#else
@group(0) @binding(2) var<storage, read> MODEL: array<f32>;
#endif
@group(0) @binding(4) var<storage, read> MASKF: array<u32>;
@group(0) @binding(6) var<storage, read_write> COARSE: array<f32>;
@group(0) @binding(16) var<uniform> S: Scalars;
#if SPARSE
#include "solver/inc/active.wgsl"

// A 30 x 6 x 8 tile plus the preceding node on each axis
// touches at most 9 x 3 x 3 bricks. Test one per lane.
var<workgroup> hit: atomic<u32>;
var<workgroup> enabled: u32;

fn activeTile(group: vec3u, lane: u32) -> bool {
  let size = vec3u(P.nex, P.ney, P.nez);
  let extent = vec3u(30, 6, 8);
  let start = group * extent;
  let lo = min(max(start, vec3u(1u)) - 1u, size - 1u) / 4u;
  let hi = min(start + extent - 1u, size - 1u) / 4u;
  let b = lo + vec3u(lane % 9u, (lane / 9u) % 3u, lane / 27u);
  if (all(b <= hi) && brickActive(b * 4u, size)) { atomicStore(&hit, 1u); }
  workgroupBarrier();
  if (lane == 0u) { enabled = atomicLoad(&hit); }
  return workgroupUniformLoad(&enabled) != 0u;
}
#endif
#include "solver/inc/node.wgsl"
#include "solver/inc/element.wgsl"
#if TOP
#include "solver/inc/load.wgsl"
#include "solver/inc/mask.wgsl"
#endif

fn write3(i: u32, v: vec3f) {
  COARSE[i] = v.x; COARSE[i + parents()] = v.y; COARSE[i + 2u * parents()] = v.z;
}

fn loadNode(q: vec3i) -> vec3f {
  let g = vec3u(q);
  if (any(g >= vec3u(P.nx, P.ny, P.nz))) { return vec3f(0); }
#if TOP
  let i = (g.z * P.ny + g.y) * P.nx + g.x;
  var u = expand(V[i]);
  u += prolong(g, P.cx, P.cy);
  return u;
#else
  return read3(&MODEL, g.x + P.nx * (g.y + P.ny * g.z), count());
#endif
}

fn restrictMaterial(q: vec3u, g: f32, e: f32) {
  let j = q.x + P.cx * (q.y + P.cy * q.z);
  let x = sqrt(max(0.0, (e - P.emin) / (P.e0 - P.emin)));
#if SPARSE
  let keep = P.invCref == 0.0 || brickActive(q * 2u, vec3u(P.nex, P.ney, P.nez));
#else
  let keep = true;
#endif
  COARSE[j + 6u * parents()] = select(0., x, keep);
  COARSE[j + 7u * parents()] = select(0., g, keep);
}
#if TOP
var<private> obj: vec4f;
fn design(x: u32, y: u32, z: u32, ce: f32, h: f32) -> f32 {
  // Negative Laplacian with zero normal flux. Count each edge once
  // in the objective, on the side with increasing coordinates.
  let sxy = P.nex * P.ney;
  let i = x + P.nex * y + sxy * z;
  var lap = 0.0;
  var edge = 0.0;
  if (x > 0u) { lap += ce - PHI[i - 1u]; }
  if (x + 1u < P.nex) { let t = ce - PHI[i + 1u]; lap += t; edge += t*t; }
  if (y > 0u) { lap += ce - PHI[i-P.nex]; }
  if (y + 1u < P.ney) { let t = ce - PHI[i+P.nex]; lap += t; edge += t*t; }
  if (z > 0u) { lap += ce - PHI[i-sxy]; }
  if (z + 1u < P.nez) { let t = ce - PHI[i+sxy]; lap += t; edge += t*t; }
  let e = Ei(ce);
  let g = -h * dEi(ce) / e + 2.0 * P.volume * ce + P.surface * (P.eps * lap + dpsi(ce) / P.eps);
  obj += vec4f(0.0, P.surface * (0.5 * P.eps * edge + psi(ce) / P.eps), ce * ce, ce);
  // At fixed stress and fixed neighboring phases the local model
  // only needs a squared stress and a constant linear term.
  let q = P.eps * P.surface;
  let b = q * (lap - 6.0 * ce) - (6.0 * P.volume) * ce;
  let M = P.volume + q + 1.e-20;
  // Strain and the neighboring material have very different ranges.
  // Encode both in phase units, preserving relative accuracy near one.
  let pair = vec2f(sqrt(sqrt(h*e/M)), -b / (6.0*M));
  LAG[i] = pack2x16unorm(pair / (1. + pair));
  return select(g, 0.0, inPad(x, y, z));
}
#endif
#include "solver/inc/layer.wgsl"
// Two halo columns and rows for assembly followed by restriction.
const CX = W / 2u - 1u;
const CY = H / 2u - 1u;
const PLANE = CX * CY;
@compute @workgroup_size(W, H)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let lx = lid.x; let ly = lid.y; let lidx = ly * W + lx;
#if TOP
  let wr = wid.x + nw.x * (wid.y + nw.y * wid.z);
  let wrD = wr + nw.x * nw.y * nw.z;
#if SPARSE
  // A skipped tile still injects its displacement. The coarse
  // correction can propagate through it without a fine residual.
  if (P.invCref > 0.0 && !activeTile(wid, lidx)) {
    let x = wid.x * CX + lidx % CX;
    let y = wid.y * CY + (lidx / CX) % CY;
    let z = wid.z * 4u + lidx / PLANE;
    if (lidx < 4u * PLANE && x < P.cx && y < P.cy && z < P.cz) {
      let j = x + P.cx * (y + P.cy * z);
      let i = 2u * (x + P.nx * (y + P.ny * z));
      write3(j + 3u * parents(), vec3f(0.));
      write3(j, expand(V[i]) + LOW[j].xyz);
      COARSE[j + 6u * parents()] = 0.;
      COARSE[j + 7u * parents()] = 0.;
    }
    if (lidx == 0u) { partial(wr, vec4f(0)); partial(wrD, vec4f(0)); }
    return;
  }
#endif
  var total = vec4f(0.0);
  let sc = S.scale * S.scale * P.invCref;
#endif
  // A 32x8 tile produces 15x3 coarse nodes. The two extra layers
  // supply the neighbors needed by assembly and nodal restriction.
  let cx0 = i32(wid.x * CX);
  let cy0 = i32(wid.y * CY);
  let cz0 = i32(wid.z * 4u);
  let cz1 = min(cz0 + 4, i32(P.cz));
  let bx = 2 * cx0 - 2;
  let by = 2 * cy0 - 2;
  let ex = bx + i32(lx);
  let ey = by + i32(ly);
  let zStart = 2 * cz0 - 2;
  var u: mat4x3f;
  var p: mat4x3f;
  var prev = 0.0;
  var accum = vec3f(0.0);
  var accCur = vec3f(0.0);
  let ci = lidx % CX;
  let cj = lidx / CX;
  for (var ez = zStart - 1; ez < 2 * cz1; ez++) {
    let upper = readLayer(lidx, vec3i(bx, by, ez + 1));
    let q = vec3u(vec3i(ex, ey, ez));
    let owned = lx >= 2u && ly >= 2u && ez >= 2 * cz0;
    var cur = 0.0;
    var g = 0.0;
    var f = Element();  // No element above the last node. Reset on every layer.
    if (ez >= zStart && all(q < vec3u(P.nex, P.ney, P.nez))) {
#if TOP
      let phi = PHI[q.x + P.nex * (q.y + P.ney * q.z)];
      let e = Ei(phi);
      cur = e;
#else
      // At an inner level we are already at the injected displacement.
      // The predictor changes its residual by -K(E' d) Iu and its
      // design defect by lambda d. Use the predicted stiffness below.
      let i = q.x + P.nx * (q.y + P.ny * q.z);
      let x = MODEL[i + 6u * count()];
      let r = MODEL[i + 7u * count()];
      let d = predictor(x, r, S.relaxation);
      let de = dEi(x) * d;
      let e = f32(P.factor) * de;
      cur = Ei(x) + de;
      g = r + stiffness(x, r) * d / max(P.designStep, 1.e-4);
#endif
      f = apply(u, upper, e);
#if TOP
      if (owned) {
        let h = work(f, u, upper);
        total.y += h;
        g = design(q.x, q.y, q.z, phi, max(0.0, sc * h));
      }
#endif
    }
    if (ez >= 2 * cz0 - 1) {
      scatter(lidx, f, p, cur, prev, g);
      var rf = vec3f(0.0);
      if (lx > 0u && ly > 0u && all(q < vec3u(P.nx, P.ny, P.nz))) {
        let a = gather(lidx, f.lo[0] + p[0]);
        let m = nodeMask(&MASKF, q.x, q.y, q.z, P.nx, P.ny);
        if (((ex | ey | ez) & 1) == 0) {
          let c = q / 2u;
          write3(c.x + P.cx * (c.y + P.cy * c.z), u[0]);
        }
#if TOP
#if SPARSE
        if (P.invCref == 0.0 || brickActive(q, vec3u(P.nex, P.ney, P.nez))) {
#endif
          let force = loadAt(q.x, q.y, q.z);
          rf = (force / S.scale - a) * m;
          if (owned) {
            let i = q.x + P.nx * (q.y + P.ny * q.z);
            let d = ${ADD_OMEGA} * jacobi(lidx, cur, prev, rf, m);
            total.x += force.y * m.y * u[0].y;
            total.z += force.y * force.y * m.y;
            total.w += dot(rf, rf);
            obj.x += dot(rf, d);
            NEXT[i] = compress(expand(V[i]) + d);
          }
#if SPARSE
        }
#endif
#else
        let j = q.x + P.nx * (q.y + P.ny * q.z);
        rf = (read3(&MODEL, j + 3u * count(), count()) - a) * m;
#endif
      }
      // Reuse the layer buffer for restriction.
      ux[lidx] = rf.x; uy[lidx] = rf.y; uz[lidx] = rf.z;
      workgroupBarrier();
      if (lidx < PLANE) {
        let cidx = (2u * cj + 2u) * W + 2u * ci + 2u;
        let cx = u32(cx0) + ci;
        let cy = u32(cy0) + cj;
        if (ez >= cz0 * 2 && ez < i32(P.nez) && cx + 1u < P.cx && cy + 1u < P.cy) {
          // Two faces of four cells give the block averages.
          let j = cidx;
          let v = (corner[j].w + corner[j + 1u].w) + (corner[j + W].w + corner[j + W + 1u].w);
          let e = vec4f(right[j].w, right[j + 1u].w, right[j + W].w, right[j + W + 1u].w);
          accum += vec3f(v, (e.x + e.y) + (e.z + e.w), dot(e, e));
          if ((ez & 1) == 1) {
            // A trilinear correction can strain just one stiff child.
            // Preserve the average on smooth blocks and limit how soft
            // the coarse operator can become at an isolated member.
            let mean = accum * 0.125;
            let modulus = max(mean.y, 0.75 * sqrt(mean.z));
            restrictMaterial(vec3u(cx, cy, q.z / 2u), mean.x, modulus);
            accum = vec3f(0.0);
          }
        }
        let sC = readNode(cidx);
        let sE = readNode(cidx - 1u) + readNode(cidx + 1u) + readNode(cidx - W) + readNode(cidx + W);
        let sK = readNode(cidx - W - 1u) + readNode(cidx - W + 1u)
               + readNode(cidx + W - 1u) + readNode(cidx + W + 1u);
        let xySum = sC + 0.5 * sE + 0.25 * sK;
        let relZ = u32(ez - (2 * cz0 - 1));
        if ((relZ & 1u) == 0u) {
          let half = 0.5 * xySum;
          if (relZ > 0u) {
            let ck = u32(cz0) + (relZ >> 1u) - 1u;
            if (cx < P.cx && cy < P.cy && ck < P.cz) {
              // Apply the child's support mask when forming its residual.
              write3(3u * parents() + (ck * P.cy + cy) * P.cx + cx, accCur + half);
            }
          }
          accCur = half;
        } else {
          accCur += xySum;
        }
      }
    }
    workgroupBarrier();
    prev = cur;
    u = upper;
    p = f.hi;
  }

#if TOP
  right[lidx] = total;
  top[lidx] = obj;
  workgroupBarrier();
  for (var k = 128u; k > 0u; k /= 2u) {
    if (lidx < k) { right[lidx] += right[lidx+k]; top[lidx] += top[lidx+k]; }
    workgroupBarrier();
  }
  if (lidx == 0u) { partial(wr, right[0]); partial(wrD, top[0]); }
#endif
}
