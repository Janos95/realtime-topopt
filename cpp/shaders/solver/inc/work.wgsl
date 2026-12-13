// Three signed 18-bit mantissas with one binary exponent.
// The y component straddles the two words. This layout keeps
// the exponent at its usual floating point offset.
#if PACK_WORK
alias Work = vec2u;
fn compress(v: vec3f) -> Work {
  let a = abs(v);
  let scale = bitcast<u32>(max(1.e-30, max(a.x, max(a.y, a.z)))) & 0x7f800000u;
  // 254 minus the biased exponent is the exponent of the reciprocal.
  let s = bitcast<f32>(0x7f000000u - scale);
  let t = bitcast<vec3u>(vec3i(round(v * s * 65535.)));
  return vec2u((t.x & 0x3ffffu) | (t.y << 18u),
               (t.z & 0x3ffffu) | ((t.y << 4u) & 0x3c0000u) | scale);
}

fn expand(q: Work) -> vec3f {
  let s = bitcast<f32>(q.y & 0x7f800000u);
  let t = vec3u(q.x, (q.x >> 18u) | ((q.y & 0x3c0000u) >> 4u), q.y);
  // Put each sign bit at bit 31. Undo the shift after conversion.
  return vec3f(bitcast<vec3i>(t << vec3u(14))) * (s * (1. / (65535. * 16384.)));
}
#else
struct Work { x: f32, y: f32, z: f32 }
fn compress(v: vec3f) -> Work { return Work(v.x, v.y, v.z); }
fn expand(q: Work) -> vec3f { return vec3f(q.x, q.y, q.z); }
#endif

fn read3(v: ptr<storage, array<f32>, read>, i: u32, count: u32) -> vec3f {
  return vec3f((*v)[i], (*v)[i + count], (*v)[i + 2u * count]);
}
