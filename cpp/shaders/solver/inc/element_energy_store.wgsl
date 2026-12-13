@group(0) @binding(4) var<storage, read> S: array<f32>;
const AE_INV_SC: f32 = ${AE_INV_SCALE};

fn loadAE(ex: u32, ey: u32, ez: u32, sxy: u32) -> f32 {
  let pair = unpack2x16float(AE[(ez >> 1u) * sxy + ey * P.nex + ex]);
  let sa = select(pair.x, pair.y, (ez & 1u) != 0u) * AE_INV_SC;
  return sa * sa * S[163];
}
