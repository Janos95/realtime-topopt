// Each lane applies one element. Keep the lower face in registers,
// sharing the next layer of displacements and the off-lane forces.
const W = 32u;
const H = 8u;
const PITCH = W + 1u;
const NODES = PITCH * (H + 1u);
var<workgroup> ux: array<f32, NODES>;
var<workgroup> uy: array<f32, NODES>;
var<workgroup> uz: array<f32, NODES>;
var<workgroup> right: array<vec4f, W * H>;
var<workgroup> top: array<vec4f, W * H>;
var<workgroup> corner: array<vec4f, W * H>;
fn readNode(i: u32) -> vec3f { return vec3f(ux[i], uy[i], uz[i]); }

// Share one face and keep the four corners in registers across layers.
fn readLayer(lane: u32, origin: vec3i) -> mat4x3f {
  for (var i = lane; i < NODES; i += (W * H)) {
    let w = loadNode(origin + vec3i(i32(i % PITCH), i32(i / PITCH), 0));
    ux[i] = w.x; uy[i] = w.y; uz[i] = w.z;
  }
  workgroupBarrier();
  let c = lane + lane / W;
  return mat4x3f(readNode(c), readNode(c + 1u), readNode(c + PITCH), readNode(c + PITCH + 1u));
}

fn scatter(lane: u32, f: Element, p: mat4x3f, cur: f32, prev: f32, g: f32) {
  right[lane] = vec4f(f.lo[1] + p[1], cur);
  top[lane] = vec4f(f.lo[2] + p[2], prev);
  corner[lane] = vec4f(f.lo[3] + p[3], g);
  workgroupBarrier();
}

fn gather(i: u32, own: vec3f) -> vec3f {
  return (own + right[i - 1u].xyz) + (top[i - W].xyz + corner[i - PITCH].xyz);
}

fn jacobi(i: u32, cur: f32, prev: f32, residual: vec3f, mask: vec3f) -> vec3f {
  return solveBlock3x3(cur, right[i - 1u].w, right[i - W].w, right[i - PITCH].w,
                       prev, top[i - 1u].w, top[i - W].w, top[i - PITCH].w, residual, mask);
}
