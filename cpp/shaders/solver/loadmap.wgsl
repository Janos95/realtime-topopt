#include "solver/inc/ribbon.wgsl"
@group(0) @binding(1) var<storage, read> MASK: array<u32>;
@group(0) @binding(2) var LOAD_TEX: texture_storage_2d<r32uint, write>;
@group(0) @binding(3) var<storage, read_write> PART: array<vec4f>;
var<workgroup> sh: array<f32, 256>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let lidx = lid.y * 16u + lid.x;
  let ix = wid.x * 16u + lid.x;
  let iz = wid.y * 16u + lid.y;
  let nnx = R.nex + 1u;
  let nny = R.ney + 1u;
  let nnz = R.nez + 1u;
  var weights = 0.0;
  if (ix < nnx && iz < nnz) {
    let qx = f32(ix) * R.h;
    let qz = f32(iz) * R.h;
    let col = ribbonAt(qx, qz, true);
    let loadR = max(R.prims[min(col.index, 63u)].a.w - 0.5 * R.h, 0.5 * R.h);
    var top = -1.0;
    if (col.index < 64u && col.d2 <= loadR * loadR) {
      top = col.top;
      let stride = (nnx + 7u) >> 3u;
      for (var iy = u32(top); iy <= u32(ceil(top)); iy++) {
        let mw = MASK[(iz * nny + iy) * stride + (ix >> 3u)];
        let freeY = (mw >> ((ix & 7u) * 4u + 1u)) & 1u;
        let w = (1.0 - abs(f32(iy) - top)) * f32(freeY);
        weights += w;
      }
    }
    textureStore(LOAD_TEX, vec2u(ix, iz), vec4u(bitcast<u32>(top)));
  }
  sh[lidx] = weights;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lidx < s) { sh[lidx] += sh[lidx + s]; }
    workgroupBarrier();
  }
  if (lidx == 0u) {
    let i = wid.y * nwg.x + wid.x;
    PART[i] = vec4f(sh[0], select(0.0, R.totalForce, i == 0u), 0.0, 0.0);
  }
}
