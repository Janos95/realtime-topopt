let r = hash4(vec4u(u32(x0)) + vec4u(0u, 1u, 2u, 3u), u32(yc), u32(zc));
let dither = vec4f(r >> vec4u(8u)) / 16777216.0;
let q = vec4u(min(floor(clamp(v, vec4f(0.0), vec4f(1.0)) * 255.0 + dither), vec4f(255.0)));
V[(u32(zc) * U.ny + u32(yc)) * U.rowWords + u32(x0 >> 2u)] = q.x | (q.y << 8u) | (q.z << 16u) | (q.w << 24u);
for (var k = 0; k < 4; k++) {
  textureStore(T, vec3i(x0 + k, yc, zc), vec4f(f32(q[k]) / 255.0, 0.0, 0.0, 0.0));
}
