// Smoke test of the web page (3d.html -> cpp/web/) in headless Chromium, through ?readback=1 (headless Chrome cannot
// present a WebGPU canvas here): every scene starts and advances, the scene selector switches (also between the
// footbridge and the other scenes, which use different load types), dragging the load gizmo / a spline handle / the
// clearance box changes the scene, and nothing is reported on the console.
//   node cpp/tests/page_check.mjs [n=64] [outdir for screenshots] [extra URL parameters]     needs playwright (npm install)
import http from 'http';
import fs from 'fs';
import path from 'path';
import { chromium } from 'playwright';
const ROOT = new URL('../../', import.meta.url).pathname;
const n = process.argv[2] || '64', shots = process.argv[3] || null;
const TYPES = { '.html': 'text/html', '.css': 'text/css', '.js': 'text/javascript', '.wasm': 'application/wasm' };
const server = http.createServer((req, res) => {
  const file = path.join(ROOT, new URL(req.url, 'http://x').pathname);
  if (!file.startsWith(ROOT) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) { res.writeHead(404); return res.end(); }
  res.writeHead(200, { 'content-type': TYPES[path.extname(file)] || 'application/octet-stream' });
  fs.createReadStream(file).pipe(res);
});
await new Promise(r => server.listen(0, '127.0.0.1', r));
const browser = await chromium.launch({ headless: true, args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width: 1280, height: 900 }, hasTouch: true });
const problems = [], log = [];
page.on('console', m => { if (m.type() === 'error' || m.type() === 'warning') log.push(m.text()); });
page.on('pageerror', e => log.push('pageerror: ' + e.message));
const demo = () => page.evaluate(() => window.__demo);
const settled = async (key, minUpdates) => {
  await page.waitForFunction(([k, u]) => window.__demo && window.__demo.sceneKey === k && !window.__demo.busy && window.__demo.updates >= u && window.__demo.stats, [key, minUpdates], { timeout: 240000, polling: 200 });
  return demo();
};
const dragBy = async (x, y, dx, dy, steps = 10) => {
  const box = await page.locator('#overlay').boundingBox();
  await page.mouse.move(box.x + x, box.y + y); await page.mouse.down();
  for (let i = 1; i <= steps; i++) {
    await page.mouse.move(box.x + x + dx * i / steps, box.y + y + dy * i / steps);
    if (i < steps) await page.waitForTimeout(40);
  }
  await page.mouse.up();
};
// Move between the center, arrows and squares with real pointer events.
// Every coordinate on the chosen plane must move, and the third must stay fixed.
const checkControls = async (target, moves) => {
  const position = () => page.evaluate(t => {
    if (t === 'spline') return window.__footbridge().points[2];
    const p = t === 'box' ? window.__footbridge().clearBox : window.__demo.load;
    return [p.cx, p.cy, p.cz];
  }, target);
  const rect = await page.locator('#overlay').boundingBox();
  for (const [axes, dx, dy] of moves) {
    if (target !== 'load') {
      const f = await page.evaluate(() => window.__footbridge());
      const [x, y] = target === 'box' ? f.boxScreen : f.handles.find(h => h.index === 2).screen;
      await page.mouse.move(rect.x + x, rect.y + y);
    }
    const g = await page.evaluate(() => window.__gizmo());
    const handle = g?.tips[axes] || g?.planes[axes];
    if (!handle) { problems.push(target + ': missing ' + axes + ' handle'); continue; }
    const before = await position();
    await dragBy(...handle, dx, dy, 2);
    const after = await position();
    if (after.some((v, i) => (v !== before[i]) !== axes.includes('xyz'[i])))
      problems.push(`${target}: wrong axes on ${axes} drag (${before} → ${after})`);
  }
};
// extra URL parameters as a third argument, e.g. "sparse=0&coarse=0"
const extra = process.argv[4] ? '&' + process.argv[4] : '';
await page.goto(`http://127.0.0.1:${server.address().port}/3d.html?readback=1&n=${n}${extra}`);
for (const [i, key] of ['footbridge', 'base', 'deck', 'corners', 'footbridge'].entries()) {
  if (i) await page.selectOption('#scene', key);
  await page.waitForTimeout(600);
  const d0 = await settled(key, 40);
  const bridge = key === 'footbridge';
  const help = await page.textContent('#sceneHelp');
  if (!help.includes({footbridge: 'orange', deck: 'center dot', base: 'wrist', corners: 'corner'}[key]))
    problems.push(`${key}: wrong scene instructions`);
  if (key === 'footbridge') {
    const f0 = await page.evaluate(() => window.__footbridge());
    const h = f0.handles.find(h => h.index === 3);
    await dragBy(h.screen[0], h.screen[1], 20, -50);
    const f1 = await page.evaluate(() => window.__footbridge());
    await dragBy(f1.boxScreen[0], f1.boxScreen[1], 150, -75);
    const f2 = await page.evaluate(() => window.__footbridge());
    if (f1.points[3][2] === f0.points[3][2]) problems.push('footbridge: the spline handle did not move');
    if (f2.clearBox.cz === f1.clearBox.cz) problems.push('footbridge: the clearance box did not move');
    if (f1.points[3][0] !== f0.points[3][0] || f1.points[3][1] !== f0.points[3][1] ||
        f2.clearBox.cx !== f1.clearBox.cx || f2.clearBox.cy !== f1.clearBox.cy)
      problems.push('footbridge: lateral drag changed the span or height');
    await checkControls('spline', [['y', 0, 44], ['x', 23, 5], ['z', 15, -4], ['xy', -12, 12], ['yz', -10, 12], ['xz', -8, 6]]);
    await checkControls('box', [['y', 0, -35], ['x', -22, 2], ['z', 18, 3], ['xy', 14, -9], ['yz', -12, -9], ['xz', 10, 7]]);
    const rect = await page.locator('#overlay').boundingBox();
    await page.mouse.click(rect.x + 20, rect.y + 20);
    if (await page.evaluate(() => window.__gizmo())) problems.push('footbridge: click on background did not deselect');
    if (!f2.loadArrows) problems.push('footbridge: no load arrows');
  } else {
    const g = await page.evaluate(() => window.__gizmo());
    const x = g.c[0] + 0.7 * (g.tips.y[0] - g.c[0]), y = g.c[1] + 0.7 * (g.tips.y[1] - g.c[1]);
    if (key === 'deck') {
      // Touch just off the shaft, move and release quickly while paused.
      await page.click('#toggle');
      const paused = await demo(), rect = await page.locator('#overlay').boundingBox();
      const client = await page.context().newCDPSession(page);
      const touch = (type, dy) => client.send('Input.dispatchTouchEvent', { type, touchPoints: dy == null ? [] : [{ x: rect.x + x + 15, y: rect.y + y + dy }] });
      await touch('touchStart', 0); await touch('touchMove', 60); await touch('touchEnd');
      await client.detach();
      await page.waitForFunction(elapsed => window.__demo.elapsed > elapsed, paused.elapsed);
      if ((await demo()).encoded !== paused.encoded) problems.push('deck: solver advanced while paused');
      await page.click('#toggle');
    } else await dragBy(...g.tips.y, 0, 60);  // grab the F badge itself
    const d1 = await demo();
    if (d1.load.cy === d0.load.cy || d1.load.cx !== d0.load.cx || d1.load.cz !== d0.load.cz)
      problems.push(`${key}: expected motion along Y only`);
    if (key === 'deck') {
      const c = await page.evaluate(() => window.__gizmo().c);
      await dragBy(...c, 110, 22);
      const moved = (await demo()).load;
      if (moved.cy !== d1.load.cy || Math.abs(moved.cx - d1.load.cx) < 0.08) problems.push('deck: center drag left the deck plane');
      // The center drag reaches the near edge. Pull back into the slab.
      await checkControls('load', [['xz', -140, -60]]);
      if (moved.cz - (await demo()).load.cz < 0.08) problems.push('deck: load cannot cross the deck');
    }
    if (key === 'base') {
      const c = await page.evaluate(() => window.__gizmo().c);
      await dragBy(c[0], c[1], -28, 8);
      const moved = await page.evaluate(() => window.__gizmo().c);
      if (Math.hypot(moved[0] - c[0] + 28, moved[1] - c[1] - 8) > 1.5) problems.push('base: center lost the pointer');
      await checkControls('load', [['xy', -14, 11], ['yz', 14, 12], ['xz', -19, -6]]);
    }
  }
  await page.waitForTimeout(2500);
  const d = await demo();
  if (!(d.updates > d0.updates)) problems.push(`${key}: no updates after the drag`);
  if (!(d.stats && d.stats.volFrac > 0.005 && d.stats.volFrac < 0.6 && isFinite(d.stats.J))) problems.push(`${key}: implausible statistics ${JSON.stringify(d.stats)}`);
  console.log(`${key}: update ${d.updates}, J ${d.stats?.J?.toFixed(4)}, ${(100 * d.stats?.volFrac).toFixed(2)}% material, ${d.fps.toFixed(0)} frames/s, ${d.updRate.toFixed(0)} updates/s (headless, readback path)`);
  if (shots) { fs.mkdirSync(shots, { recursive: true }); await page.screenshot({ path: `${shots}/page_${n}_${key}.png` }); }
}
for (const l of log) problems.push('console: ' + l.slice(0, 300));
await browser.close(); server.close();
console.log(problems.length ? problems.join('\n') : 'page check passed');
process.exit(problems.length ? 1 : 0);
