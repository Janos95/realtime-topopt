// Each temporary vector belongs to one node. Store three half floats
// and a shared power of two in eight bytes. A large value at one node
// never reduces precision at another, even across sudden load changes.
#if PACK_WORK
alias Work = vec2u;
fn compress(v: vec3f) -> Work {
  let a = abs(v);
  let scale = bitcast<u32>(max(1e-30, max(a.x, max(a.y, a.z)))) & 0x7f800000u;
  let w = v * bitcast<f32>(0x7f000000u - scale);  // reciprocal of scale
  return vec2u(pack2x16float(w.xy), pack2x16float(vec2f(w.z, 0.0)) | scale);
}

fn expand(q: Work) -> vec3f {
  let scale = bitcast<f32>(q.y & 0x7f800000u);
  return vec3f(unpack2x16float(q.x), unpack2x16float(q.y).x) * scale;
}
#else
struct Work { x: f32, y: f32, z: f32 }
fn compress(v: vec3f) -> Work { return Work(v.x, v.y, v.z); }
fn expand(q: Work) -> vec3f { return vec3f(q.x, q.y, q.z); }
#endif
