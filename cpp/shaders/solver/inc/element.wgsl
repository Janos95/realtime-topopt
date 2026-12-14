const D0_BLK:  f32 = ${D0_BLK};
const C0_BLK:  f32 = ${C0_BLK};

struct Element { lo: mat4x3f, hi: mat4x3f };

#if !TOP
fn model3(i: u32) -> vec3f {
  return vec3f(MODEL[i], MODEL[i + count()], MODEL[i + 2u * count()]);
}
#endif

// Symmetric 2D Hadamard transform. Applying it to the two faces
// maps nodal values to the constant, x, y and xy modes and back.
fn face(a: vec3f, b: vec3f, c: vec3f, d: vec3f) -> mat4x3f {
  let s = a + b; let t = c + d;
  let p = a - b; let q = c - d;
  return mat4x3f(s + t, p + q, s - t, p - q);
}

fn apply(u: mat4x3f, v: mat4x3f, Ee: f32) -> Element {
  // Take edge differences first to remove rigid translation.
  let x = face(u[0] - u[1], u[2] - u[3], v[0] - v[1], v[2] - v[3]);
  let y0 = (u[0] - u[2]) + (u[1] - u[3]);
  let y1 = (v[0] - v[2]) + (v[1] - v[3]);
  let z = u - v;
  // Q1 stiffness in modal coordinates. The linear terms couple
  // through divergence and symmetric strain. The three mixed modes
  // are indexed by their missing axis (yz, zx, xy).
  let a = mat3x3f(x[0], y0 + y1, (z[0] + z[1]) + (z[2] + z[3]));
  let b = mat3x3f(y0 - y1, x[2], x[1]);
  let lam = Ee * ${K_LAM};
  let mu = Ee * ${K_MU};
  let p = lam * (a[0].x + a[1].y + a[2].z);
  let q = b[0].x + b[1].y + b[2].z;
  var f = mu * (a + transpose(a));
  var g = (mu + lam / 3.0) * b + (lam / 3.0) * transpose(b);
  f[0].x += p; f[1].y += p; f[2].z += p;
  g[0].x = (mu / 3.0) * (b[0].x + q);
  g[1].y = (mu / 3.0) * (b[1].y + q);
  g[2].z = (mu / 3.0) * (b[2].z + q);
  let h = (Ee * (D0_BLK / 16.0)) * x[3];
  return Element(face(f[2], f[0] + g[1], f[1] + g[0], g[2] + h),
                 face(-f[2], f[0] - g[1], f[1] - g[0], g[2] - h));
}

fn work(f: Element, u: mat4x3f, v: mat4x3f) -> f32 {
  return dot(f.lo[1], u[1] - u[0]) + dot(f.lo[2], u[2] - u[0]) + dot(f.lo[3], u[3] - u[0]) + dot(f.hi[0], v[0] - u[0])
       + dot(f.hi[1], v[1] - u[0]) + dot(f.hi[2], v[2] - u[0]) + dot(f.hi[3], v[3] - u[0]);
}

fn solveBlock3x3(e0: f32, e1: f32, e2: f32, e3: f32, e4: f32, e5: f32, e6: f32, e7: f32, r: vec3f, mask: vec3f) -> vec3f {
  // The eight corner blocks have equal diagonal and four distinct
  // signs for their cross-terms. Group the opposite corners in pairs.
  let t = vec4f(e0+e7, e1+e6, e2+e5, e3+e4);
  let s = t.x + t.y + t.z + t.w;
  let d = D0_BLK * s;
  if (d <= 0.0) { return vec3f(0); }
  // Off-diagonal entries (yz, zx, xy). Drop constrained rows
  // and columns before inverting the symmetric block.
  let v = r * mask;
  let b = C0_BLK * (2.0 * (t.x + t.yzw) - s) * mask.yzx * mask.zxy;
  let adj = b.yzx * b.zxy - d*b;
  let det = d * (d*d - dot(b, b)) + 2.0 * b.x * b.y * b.z;
  return ((d*d - b*b)*v + adj.yzx*v.zxy + adj.zxy*v.yzx) / det;
}
