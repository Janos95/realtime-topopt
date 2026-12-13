// composite the wall that lie before the next volume sample at tc
{
    let tc = ${TC};
    if (!wallDone && tW < 1e8 && tW <= tc) {
      wallDone = true;
      let pw = o + tW * d;
      let hatch = fract((pw.x + pw.y + pw.z) * 22.0) < 0.18;
      let wc = select(vec3f(0.62, 0.56, 0.92), vec3f(0.38, 0.31, 0.84), hatch);
      let aw = select(0.55, 0.9, hatch);
      amb += Tr * aw * wc; Tr *= 1.0 - aw;
    }
  }
