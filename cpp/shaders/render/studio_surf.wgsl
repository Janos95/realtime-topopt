// composite the supports / clearance box that lie before the next volume sample at tc
{
    let tc = ${TC};
    if (!c0Done && tC0 < 1e8 && tC0 <= min(tc, tW)) {
      c0Done = true;
      let cb = shadeClearBox(o + tC0 * d, tC0, pixA, false);
      cFlat += Tr * cb.a * cb.rgb; Tr *= 1.0 - cb.a;
    }
    if (!wallDone && tW < 1e8 && tW <= tc) {
      wallDone = true;
      let pw = o + tW * d;
      // hatched violet slab; the stripes are box-filtered over the pixel footprint
      let fwd = max(tW * pixA * 33.0, 1e-4);
      let hd = abs(fract((pw.x + pw.y + pw.z) * 22.0 - 0.09 + 0.5) - 0.5);
      let hatch = clamp((0.09 - hd) / fwd + 0.5, 0.0, 1.0);
      let wc = mix(vec3f(0.80, 0.70, 1.55), vec3f(0.34, 0.25, 1.0), hatch);
      let aw = mix(0.5, 0.9, hatch);
      cFlat += Tr * aw * wc; Tr *= 1.0 - aw;
    }
    if (!c0Done && tC0 < 1e8 && tC0 <= tc) {
      c0Done = true;
      let cb = shadeClearBox(o + tC0 * d, tC0, pixA, false);
      cFlat += Tr * cb.a * cb.rgb; Tr *= 1.0 - cb.a;
    }
    if (!c1Done && tC1 < 1e8 && tC1 <= tc) {
      c1Done = true;
      let cb = shadeClearBox(o + tC1 * d, tC1, pixA, true);
      cFlat += Tr * cb.a * cb.rgb; Tr *= 1.0 - cb.a;
    }
  }
