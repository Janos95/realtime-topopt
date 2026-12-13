#include "solver/inc/work.wgsl"
// Gather the free design and displacement together, anchored to the supports.
struct Grid { nx: u32, ny: u32, nz: u32, floor: u32 }
@group(0) @binding(0) var<uniform> G: Grid;
@group(0) @binding(1) var<storage, read> phi: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<Work>;
@group(0) @binding(3) var<uniform> motion: array<vec4f, ${SHIFT_N}>;
@group(0) @binding(9) var<storage, read> low: array<vec4f>;
#if REGIONS
#include "solver/inc/region.wgsl"
@group(0) @binding(4) var<storage, read> region: array<u32>;
@group(0) @binding(5) var<storage, read> saved: array<f32>;
#endif
@group(0) @binding(6) var<storage, read_write> next: array<f32>;
@group(0) @binding(7) var<storage, read_write> state: array<Work>;
@group(0) @binding(8) var<storage, read> mask: array<u32>;

fn cell(p: vec3u) -> u32 { return p.x + G.nx * (p.y + G.ny * p.z); }
fn node(p: vec3u) -> u32 { return p.x + (G.nx + 1u) * (p.y + (G.ny + 1u) * p.z); }

fn freePhi(p: vec3u) -> f32 {
  let i = cell(p);
#if REGIONS
  if (inRegion(&region, p, G.nx, G.ny)) { return saved[i]; }
#endif
  return phi[i];
}

fn shift(g: vec3f, m: vec4f) -> vec3f {
  if (G.floor != 0u) {
    return vec3f(0.0, m.xy) * smoothstep(0.0, max(m.z, 1.0), g.y);
  }
  // Translate the entire loaded patch. Taper the transverse motion to
  // zero at the domain faces so a long sweep doesn't clip off members.
  let tip = motion[G.nx + 1u];
  let size = vec2f(f32(G.ny), f32(G.nz));
  let span = 2.0 * (tip.zw + abs(m.xy));
  let lo = max(vec2f(1.0), min(tip.xy - tip.zw, span));
  let hi = max(vec2f(1.0), min(size - tip.xy - tip.zw, span));
  let w = min(g.yz / lo, (size - g.yz) / hi);
  return vec3f(m.w * min(1.0, g.x / m.z), m.xy * min(vec2f(1.0), w));
}

@compute @workgroup_size(32, 4)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let n = vec3u(G.nx, G.ny, G.nz);
  if (any(g > n)) { return; }
  let m = motion[g.x];
  let c = vec3f(g) + shift(vec3f(g) + 0.5, m);
  let a = clamp(c, vec3f(0.0), vec3f(n - 1u));
  let b = clamp(vec3f(g) + shift(vec3f(g), m), vec3f(0.0), vec3f(n));
  var u = vec3f(0.0);
  var fraction = 0.0;
  let bh = 0.5 * b;
  let cn = n / 2u + 1u;
  for (var k = 0u; k < 8u; k++) {
    let step = vec3u(k & 1u, (k >> 1u) & 1u, k >> 2u);
    let wf = 1.0 - abs(vec3f(step) - fract(a));
    let wu = 1.0 - abs(vec3f(step) - fract(b));
    let i = node(min(n, vec3u(b) + step));
    // Transport the material contribution to E, proportional to max(phi, 0)^2.
    let x = max(0.0, freePhi(min(n - 1u, vec3u(a) + step)));
    fraction += x * x * (wf.x * wf.y * wf.z);
    let p = min(n / 2u, vec3u(bh) + step);
    let wh = 1.0 - abs(vec3f(step) - fract(bh));
    u += low[p.x + cn.x * (p.y + p.z * cn.y)].xyz * wh.x * wh.y * wh.z;
    u += expand(v[i]) * wu.x * wu.y * wu.z;
  }
  if (all(g < n)) {
    let inside = all(c >= vec3f(-0.5)) && all(c < vec3f(n) - 0.5);
    next[cell(g)] = select(0.0, sqrt(fraction), inside);
  }
  let word = (g.z * (G.ny + 1u) + g.y) * ((G.nx + 8u) >> 3u) + (g.x >> 3u);
  let free = mask[word] >> (4u * (g.x & 7u));
  state[node(g)] = compress(select(vec3f(0), u, (vec3u(free) & vec3u(1u, 2u, 4u)) != vec3u(0)));
}
