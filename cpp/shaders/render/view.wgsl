// Shared view and load markers for both lighting models.
struct Arrow {
  axis: vec4f,  // tip.xy, direction to tail
  size: vec4f,  // length, head length, shaft radius in pixels, opacity
};
struct Uni { eye: vec4f, fw: vec4f, rt: vec4f, up: vec4f, light: vec4f, bounds: vec4f, img: vec4f,
  counts: vec4f, // x: arrows, z: support boxes
  slo: array<vec4f, 6>, shi: array<vec4f, 6>,
  skip: vec4f, // x: primary empty threshold, y: shadow threshold, z: brick edge in cells
  bd: vec4f,   // brick grid size
  key: vec4f,  // rgb: key light (irradiance / pi), w: tan of its angular radius
  sky: vec4f,  // rgb: zenith radiance, w: range of the ambient occlusion
  hor: vec4f,  // rgb: horizon radiance, w: floor height
  gnd: vec4f,  // rgb: floor albedo, w: radius of the light pool on the floor
  alb: vec4f,  // rgb: albedo, w: roughness
  f0: vec4f,   // rgb: specular reflectance at normal incidence, w: metalness
  post: vec4f, // exposure, vignette, contrast, saturation
  misc: vec4f, // x: brightness of the far floor, y: start offset of the cones (cells), z: range of the floor occlusion, w: rim light
  c0: vec4f,   // rgb: radiance of the unshadowed floor, w: fraction of it that lights the part from below
  nrm: vec4f,  // x: level of NT for the smooth normals
  cblo: vec4f, // xyz: clearance box min, w: enabled
  cbhi: vec4f, // xyz: clearance box max, w: highlight
  arrows: array<Arrow, 32>
};
@group(0) @binding(0) var<uniform> U: Uni;
@group(0) @binding(1) var T: texture_3d<f32>;
@group(0) @binding(2) var SM: sampler;
@group(0) @binding(4) var<storage, read> BR: array<u32>;

fn phiAt(p: vec3f) -> f32 {
  return textureSampleLevel(T, SM, p / vec3f(U.eye.w, 1.0, U.fw.w), 0.0).r;
}

// Central differences across two cells on either side of the sample.
// Studio treats space outside the domain as void, giving cut faces a normal.
fn gradient(p: vec3f, h: f32) -> vec3f {
  let d = vec3f(2.0 * h, 0.0, 0.0);
  let hi = vec3f(phiAt(p + d), phiAt(p + d.yxz), phiAt(p + d.yzx));
  let lo = vec3f(phiAt(p - d), phiAt(p - d.yxz), phiAt(p - d.yzx));
#if STUDIO
  let extent = vec3f(U.eye.w, 1.0, U.fw.w);
  return hi * saturate((extent - p) / h - 1.5) - lo * saturate(p / h - 1.5);
#else
  return hi - lo;
#endif
}

// Union coverage keeps overlapping arrows from flashing darker during orbit.
fn withForces(pix: vec2u, color: vec3f) -> vec3f {
  let p = vec2f(pix) + 0.5;
  if (any(p < U.bounds.xy) || any(p > U.bounds.zw)) { return color; }
  var coverage = 0.0;
  var outline = 0.0;
  for (var i = 0u; i < u32(U.counts.x); i++) {
    let a = U.arrows[i];
    let d = p - a.axis.xy;
    let t = dot(d, a.axis.zw);
    let w = abs(dot(d, vec2f(a.axis.w, -a.axis.z)));
    let cone = max(w - 0.38 * t, t - a.size.y);
    let shaft = max(w - a.size.z, max(a.size.y * 0.65 - t, t - a.size.x));
    let edge = min(cone, shaft);
    coverage = max(coverage, a.size.w * clamp(0.5 - edge, 0.0, 1.0));
    outline = max(outline, a.size.w * clamp(1.4 - edge, 0.0, 1.0));
  }
  return mix(mix(color, vec3f(1.0), 0.48 * outline), vec3f(0.74, 0.25, 0.19), coverage);
}
