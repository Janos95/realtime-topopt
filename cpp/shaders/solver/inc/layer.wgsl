// Each lane applies one element. Keep the lower face in registers,
// sharing the next layer of displacements and the off-lane forces.
var<workgroup> ux: array<f32, 289>;
var<workgroup> uy: array<f32, 289>;
var<workgroup> uz: array<f32, 289>;
var<workgroup> right: array<vec4f, 256>;
var<workgroup> top: array<vec4f, 256>;
var<workgroup> corner: array<vec3f, 256>;
fn readNode(i: u32) -> vec3f { return vec3f(ux[i], uy[i], uz[i]); }

// 16x16 elements share the 17x17 nodes of one face. A lane
// holds its four corners in registers across layers.
fn readLayer(lane: u32, origin: vec3i) -> mat4x3f {
  for (var i = lane; i < 289u; i += 256u) {
    let w = loadNode(origin + vec3i(i32(i % 17u), i32(i / 17u), 0));
    ux[i] = w.x; uy[i] = w.y; uz[i] = w.z;
  }
  workgroupBarrier();
  let c = lane + lane / 16u;
  return mat4x3f(readNode(c), readNode(c + 1u), readNode(c + 17u), readNode(c + 18u));
}

fn scatter(lane: u32, f: F8, p: mat4x3f, cur: f32, prev: f32) {
  right[lane] = vec4f(f.f1 + p[1], cur);
  top[lane] = vec4f(f.f2 + p[2], prev);
  corner[lane] = f.f3 + p[3];
  workgroupBarrier();
}

fn gather(i: u32, own: vec3f) -> vec3f {
  return (own + right[i - 1u].xyz) + (top[i - 16u].xyz + corner[i - 17u]);
}
