// Encode the mean opacity in two UNORM channels. Decoding is linear,
// so trilinear filtering works across both space and mip levels.
fn packOpacity(t: f32, mean: f32) -> vec4f {
  let v = 255.0 * t;
  return vec4f(floor(v) / 255.0, fract(v), 0.0, mean);
}
fn opacityAt(v: vec4f) -> f32 { return v.r + v.g / 255.0; }
