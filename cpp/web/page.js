// Interactive 3D demo, page side: controls, status text, camera, the load gizmo and the footbridge's handles (drawn on
// a 2D overlay canvas).
// The optimizer, the renderer and the frame scheduler are the C++ library in topopt_web.wasm (cpp/apps/web/main.cpp,
// built by cpp/tools/build_web.sh); every frame shows the optimizer's current iterate.
import createTopopt from './topopt_web.js?v=fas';
import { $, qs, gridPicker, noWebGPU, READBACK, retryDisplay } from '../../demo/display.js';

// The 512×256×256 grid uses about 4 GB. Start smaller on phones.
const defaultNY = matchMedia('(max-width: 760px) and (pointer: coarse)').matches ? 128 : 256;
const NY = [32, 64, 128, 192, 256].includes(+qs.get('n')) ? +qs.get('n') : defaultNY, NX = 2 * NY, NZ = NY;
gridPicker('n', NY, [64, 128, 192, 256]);

// ?k= fixes the updates per frame (fractional values allowed), ?budget= sets the GPU time per frame the scheduler aims
// for (ms), ?maxpix= caps the internal resolution, ?look=classic selects the flat shading,
// ?readback=1 draws through a 2D canvas (headless browsers without a GPU swap chain), ?orbit=1 orbits until the first drag
const MANUAL_K = qs.has('k') ? Math.max(0.1, Math.min(16, +qs.get('k') || 1)) : -1;
const TARGET_MS = +qs.get('budget'), MAXPIX = +(qs.get('maxpix') || 1.0e6);

const msg = $('msg'), canvas = $('gpu'), overlay = $('overlay'), stage = $('stage');
let M = null, SCENES = [], sceneIndex = 0, statusPtr = 0;
let running = true, busy = true, failed = false, started = false;
let W = 0, H = 0, ctx2d = null, startT = 0;
const cam = { az: 0.75, el: 0.36, dist: 3.1, fov: 32, target: null };
let autoOrbit = qs.get('orbit') === '1', lastT = performance.now();
// load (standard scenes) or footbridge state (spline control points, clearance box; owned by the module)
let load = null, fb = null, overlayDirty = true;
const sceneSel = $('scene');

function fail(text) { failed = true; busy = true; msg.textContent = text; msg.style.display = 'grid'; }
function pushCamera() {
  overlayDirty = true;
  if (M) M._tp_set_camera(cam.az, cam.el, cam.dist, cam.fov, cam.target ? 1 : 0, ...(cam.target || [0, 0, 0]));
}
const refreshFB = () => { fb = JSON.parse(M.UTF8ToString(M._tp_fb_json())); };

async function init() {
  if (!navigator.gpu) return noWebGPU();
  M = await createTopopt({ locateFile: (name, base) => base + name + '?v=fas' });
  SCENES = JSON.parse(M.UTF8ToString(M._tp_scenes_json()));
  sceneSel.replaceChildren(...SCENES.map(s => new Option(s.name, s.key)));
  sceneIndex = SCENES.findIndex(s => s.key === qs.get('scene'));
  if (sceneIndex < 0) sceneIndex = SCENES.findIndex(s => s.footbridge);
  sceneSel.value = SCENES[sceneIndex].key;
  statusPtr = M._malloc(17 * 8);
  if (READBACK) ctx2d = canvas.getContext('2d');
  M.tpPixels = (px, w, h) => { if (ctx2d && w === canvas.width && h === canvas.height) ctx2d.putImageData(new ImageData(new Uint8ClampedArray(px), w, h), 0, 0); };
  M.tpEvent = (kind, text) => {
    if (kind === 'message') { msg.textContent = text; msg.style.display = 'grid'; }
    else if (kind === 'unavailable') noWebGPU();
    else if (kind === 'error') fail(text);
    else if (kind === 'lost') {
      if (!busy && !readStatus().fps && retryDisplay()) return;
      fail('GPU device lost: ' + text + (NY >= 192 ? ' Try a smaller grid from the Grid selector.' : ''));
    }
    else if (kind === 'gpuerror') {
      console.error('GPU error:', text);
      if (busy && !failed) fail(`Could not allocate the ${NX}×${NY}×${NZ} grid on this GPU. Try a smaller grid from the Grid selector.`);
    } else if (kind === 'device') { // the solver exists: size the renderer, set up the first scene
      resize();
      new ResizeObserver(() => { clearTimeout(resize.t); resize.t = setTimeout(resize, 150); }).observe(stage);
      startScene(sceneIndex);
      if (!started) { started = true; requestAnimationFrame(loop); setInterval(() => { M._tp_request_stats(); showStatus(); }, 500); }
    } else if (kind === 'ready') {
      if (failed) return;
      msg.style.display = 'none'; busy = false; overlayDirty = true; startT = performance.now();
      sceneSel.disabled = $('toggle').disabled = $('restart').disabled = false;
      showStatus();
    }
  };
  const count = key => qs.has(key) ? Math.max(0, +qs.get(key) || 0) : -1;
  M._tp_set_options(qs.get('sparse') === '0' ? 0 : 1, count('coarse'), count('move'));
  M._tp_init(NY, sceneIndex, READBACK ? 1 : 0, qs.get('look') === 'classic' ? 1 : 0, TARGET_MS, MANUAL_K);
}

function startScene(i) {
  busy = sceneSel.disabled = true;
  sceneIndex = i;
  const sc = SCENES[i];
  $('sceneHelp').textContent = {
    footbridge: 'Drag a white point to bend the deck. Slide the orange box under the bridge to leave room for a boat.',
    deck: 'Drag the center dot over a pier and back to the middle. Use the green arrow to raise or lower the deck.',
    base: 'The four mounts on the left are fixed. Drag the wrist to change the reach of the arm. The green arrow shows the force on the pin.',
    corners: 'Pull the load towards a corner and watch the diagonal braces change.',
  }[sc.key];
  resetPointer();
  selected = -1;
  load = sc.footbridge ? null : { ...sc.load };
  if (load && load.wz < 0) delete load.wz;
  Object.assign(cam, sc.cam, { target: sc.cam.target ? [...sc.cam.target] : null });
  M._tp_start_scene(i);
  pushCamera();
  fb = null;
  if (sc.footbridge) refreshFB();
}

function resize() {
  const r = overlay.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 2);
  let w = Math.max(64, Math.round(r.width * dpr)), h = Math.max(36, Math.round(r.height * dpr));
  // the ray marcher's cost scales with pixels (and is highest while the early design is still gray), so the internal
  // resolution is capped at ~1 megapixel (?maxpix=) and the canvas is upscaled; on a 2x display this keeps rendering
  // at a quarter of the cost
  const s = Math.min(1, Math.sqrt(MAXPIX / (w * h))); w = Math.round(w * s); h = Math.round(h * s);
  // Assigning even the same canvas size erases the current controls.
  const ow = Math.round(r.width * dpr), oh = Math.round(r.height * dpr);
  if (ow !== overlay.width || oh !== overlay.height) {
    overlay.width = ow; overlay.height = oh;
    overlayDirty = true;
  }
  if (w === W && h === H) return;
  W = w; H = h;
  canvas.width = W; canvas.height = H;
  M._tp_resize(W, H);
}

function loop(t) {
  requestAnimationFrame(loop);
  const dtw = Math.min(0.1, (t - lastT) / 1000); lastT = t;
  if (autoOrbit) { cam.az += 0.12 * dtw; pushCamera(); }
  if (drag?.pending) applyMotion(drag.pending);
  // The overlay only follows edits, the camera and hover state. The solver
  // can keep iterating without repainting a full-resolution canvas.
  if (overlayDirty) {
    if (fb) M._tp_fb_highlight((drag || hover)?.handle === 100 ? 1 : 0);
    drawGizmo();
    overlayDirty = false;
  }
  if (!failed) M._tp_frame(t, drag?.handle != null);
}

function readStatus() {
  M._tp_status(statusPtr);
  const v = M.HEAPF64.subarray(statusPtr >> 3, (statusPtr >> 3) + 17);
  return { fps: v[0], updRate: v[1], rafRate: v[2], budget: v[3], kf: v[4], cEst: v[5] < 0 ? null : v[5], rEst: v[6] < 0 ? null : v[6], updates: v[7],
    stats: v[10] > 0 ? { J: v[8], volFrac: v[9], C: v[14], res: v[15] } : null, loadPad: v[13], encoded: v[12], coarse: v[16] > 0.5 };
}
function showStatus() {
  if (!M || failed) return;
  const s = readStatus();
  const parts = [running ? `${s.fps.toFixed(0)} frames/s · ${s.updRate.toFixed(0)} updates/s` : 'paused', `update ${s.updates}`];
  if (s.stats && isFinite(s.stats.volFrac) && !busy) parts.push(`${(100 * s.stats.volFrac).toFixed(1)}% material`);
  if (s.coarse && !busy) parts.push('half-resolution grid');
  $('status').textContent = parts.join(' · ');
  // for automated tests
  window.__demo = { impl: 'cpp', loadPad: s.loadPad, load, footbridge: !!fb, fps: s.fps, rafRate: s.rafRate, budget: s.budget, kf: s.kf, cEst: s.cEst, rEst: s.rEst,
    updRate: s.updRate, updates: s.updates, encoded: s.encoded, stats: busy ? null : s.stats, coarse: s.coarse, sceneKey: SCENES[sceneIndex].key, NX, NY, NZ, busy, elapsed: (performance.now() - startT) / 1000 };
}

// ---- camera basis (as the renderer's setView) and projection to CSS pixels of the stage
const Lx = NX / NY, Lz = NZ / NY;
const sub = (a, b) => a.map((v, i) => v - b[i]), mul = (a, s) => a.map(v => v * s);
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], nrm = a => mul(a, 1 / Math.hypot(...a));
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
function camBasis(r = overlay.getBoundingClientRect()) {
  const tgt = cam.target || [Lx / 2, 0.45, Lz / 2], c = Math.cos(cam.el);
  const eye = [tgt[0] + cam.dist * c * Math.sin(cam.az), tgt[1] + cam.dist * Math.sin(cam.el), tgt[2] + cam.dist * c * Math.cos(cam.az)];
  const fw = nrm(sub(tgt, eye)), rt = nrm(cross(fw, [0, 1, 0])), up = cross(rt, fw);
  return { eye, fw, rt, up, t: Math.tan(cam.fov * Math.PI / 360), W: r.width, H: r.height };
}
function project(B, p) {
  const q = sub(p, B.eye), z = dot(q, B.fw);
  if (z < 1e-3) return null;
  return [(dot(q, B.rt) / (z * B.t * B.W / B.H) + 1) / 2 * B.W, (1 - dot(q, B.up) / (z * B.t)) / 2 * B.H, z];
}
const loadPoint = () => [load.cx * Lx, load.cy, load.cz * Lz];

// ---- load gizmo (standard scenes) and the footbridge's spline and clearance-box handles
const COLORS = ['#d0453c', '#3a9a4a', '#2a78d6'];
const PLANE_COLORS = ['#12919c', '#9157bd', '#d18c0d']; // YZ, XZ, XY
let drag = null, hover = null, selected = -1; // selected bridge point owns the one visible set of controls

// Both frontends use the same projected geometry, hit targets and drag constraints.
function gizmoGeom(B) {
  if (!load && !fb) return null;
  const b = fb?.clearBox;
  const p = load ? loadPoint() : selected === 100 ? [b.cx, b.cy, b.cz] : fb.points[selected - 10];
  if (!p) return null;
  const ptr = M._tp_drag_gizmo(B.W, B.H, ...p, ...(drag?.p0 || p)) >> 3;
  if (!ptr) return null;
  const v = M.HEAPF64; // app::DragGizmo: center and size, three arrows, three plane squares
  const c = [v[ptr], v[ptr + 1], v[ptr + 2]];
  const axes = COLORS.map((color, index) => {
    const i = ptr + 4 + 5 * index;
    return { index, color, ux: v[i], uy: v[i+1], vis: v[i+2], tip: [v[i+3], v[i+4]] };
  });
  const planes = PLANE_COLORS.map((color, index) => {
    const i = ptr + 4 + 15 + 7 * index;
    return { index, color, x: v[i], y: v[i+1], dx: v[i+2], dy: v[i+3], ex: v[i+4], ey: v[i+5], vis: v[i+6] };
  });
  return { c, size: v[ptr + 3], axes, planes };
}
function fbHandles(B) {
  const handles = [];
  const add = (id, p) => {
    const screen = project(B, p);
    if (screen) handles.push({ id, screen });
  };
  for (let i = 1; i < fb.points.length - 1; i++) add(10 + i, fb.points[i]);
  const b = fb.clearBox;
  if (b?.enabled) add(100, [b.cx, b.cy, b.cz]);
  return handles;
}
function pick(e, r) {
  if (busy) return null;
  const ptr = M._tp_pick_drag(r.width, r.height, e.clientX - r.left, e.clientY - r.top, selected, e.pointerType === 'touch' ? 1 : 0) >> 3;
  if (!ptr) return null;
  const v = M.HEAPF64;
  return { handle: v[ptr], axis: v[ptr+1], p: v.slice(ptr+2, ptr+5) };
}
function drawSphereHandle(g, h, scale) {
  const [cx, cy] = h.screen, box = h.id === 100;
  const active = drag?.handle === h.id, hoverOn = !drag && hover?.handle === h.id;
  const accent = box ? '#e66016' : COLORS[2], R = (active ? 10 : hoverOn ? 9.2 : 8) * scale;
  if (active || hoverOn) {
    g.beginPath(); g.arc(cx, cy, R + (active ? 6 : 4) * scale, 0, 2 * Math.PI);
    g.strokeStyle = accent; g.globalAlpha = active ? 0.55 : 0.35; g.lineWidth = 2.5 * scale; g.stroke();
    g.globalAlpha = 1;
  }
  g.save();
  g.shadowColor = 'rgba(0,0,0,0.22)'; g.shadowBlur = 5; g.shadowOffsetX = 1; g.shadowOffsetY = 2;
  g.beginPath(); g.arc(cx, cy, R, 0, 2 * Math.PI);
  const grad = g.createRadialGradient(cx - R * 0.3, cy - R * 0.35, R * 0.15, cx, cy, R);
  grad.addColorStop(0, box && !active ? '#fff4eb' : '#ffffff');
  grad.addColorStop(1, active ? accent : '#e5e7ec');
  g.fillStyle = grad; g.fill();
  g.restore();
  g.beginPath(); g.arc(cx, cy, R, 0, 2 * Math.PI);
  g.lineWidth = 2 * scale; g.strokeStyle = active ? '#ffffff' : box ? '#c34c10' : '#1d1d1f'; g.stroke();
}
function drawFootbridgeUI(g, B) {
  g.lineCap = 'round'; g.lineJoin = 'round';
  g.beginPath();
  let connected = false;
  for (const p of fb.samples) {
    const q = project(B, p);
    if (q) {
      if (connected) g.lineTo(q[0], q[1]);
      else g.moveTo(q[0], q[1]);
    }
    connected = !!q;
  }
  g.strokeStyle = 'rgba(255,255,255,0.72)'; g.lineWidth = 4.6; g.stroke();
  g.strokeStyle = 'rgba(26,98,198,0.9)'; g.lineWidth = 2.2; g.stroke();
  const marker = Math.min(1, Math.max(0.65, B.H / 300));
  for (const p of [fb.points[0], fb.points.at(-1)]) {
    const q = project(B, p);
    if (!q) continue;
    g.beginPath(); g.arc(q[0], q[1], 4 * marker, 0, 2 * Math.PI);
    g.fillStyle = 'rgba(235,236,240,0.9)'; g.fill();
    g.lineWidth = 1.5; g.strokeStyle = '#5f626c'; g.stroke();
  }
  const G = gizmoGeom(B);
  if (G) drawControls(g, G, B);
  const depth = h => h.id === selected ? 0 : h.screen[2];
  for (const h of fbHandles(B).sort((a, b) => depth(b) - depth(a))) drawSphereHandle(g, h, marker);
}
function drawControls(g, G, B) {
  const active = (drag || hover)?.axis, s = Math.min(1, G.size / 28);
  g.lineCap = 'round'; g.lineJoin = 'round';
  for (const p of G.planes) {
    if (!p.vis) continue;
    const on = active === p.index + 4, color = on ? p.color : '#45546b';
    g.beginPath();
    g.moveTo(p.x + p.dx, p.y + p.dy); g.lineTo(p.x + p.ex, p.y + p.ey);
    g.lineTo(p.x - p.dx, p.y - p.dy); g.lineTo(p.x - p.ex, p.y - p.ey);
    g.closePath();
    g.globalAlpha = on ? (drag ? 0.78 : 0.56) : 0.18 * p.vis; g.fillStyle = color; g.fill();
    g.globalAlpha = on ? 1 : p.vis;
    g.lineWidth = 4 * s; g.strokeStyle = '#fffe'; g.stroke();
    g.lineWidth = (on ? 2.4 : 1.6) * s; g.strokeStyle = color; g.stroke();
  }
  const order = a => active === a.index ? 2 : a.vis;
  for (const a of G.axes.sort((p, q) => order(p) - order(q))) {
    const on = active === a.index || (active >= 4 && active - 4 !== a.index);
    if (!on && a.vis < 0.3) continue;
    g.globalAlpha = on ? 1 : a.vis * (active >= 4 ? 0.45 : 1);
    // On a patch load the green handle points down at the load.
    const { ux, uy } = a, inner = [G.c[0] + ux * 10 * s, G.c[1] + uy * 10 * s];
    const force = load && a.index === 1;
    const [tip, tail] = force ? [inner, a.tip] : [a.tip, inner];
    const len = Math.min(12 * s, G.size / 3) * (force ? -1 : 1), base = [tip[0] - ux * len, tip[1] - uy * len];
    const w = (on ? 0.625 : 0.5) * len, shaft = () => { g.beginPath(); g.moveTo(...tail); g.lineTo(...base); };
    const head = () => { g.beginPath(); g.moveTo(...tip); g.lineTo(base[0] - uy * w, base[1] + ux * w); g.lineTo(base[0] + uy * w, base[1] - ux * w); g.closePath(); };
    g.strokeStyle = 'rgba(255,255,255,0.9)'; g.lineWidth = (on ? 7 : 6) * s; shaft(); g.stroke(); head(); g.stroke();
    g.strokeStyle = g.fillStyle = a.color; g.lineWidth = (on ? 4 : 3) * s; shaft(); g.stroke(); head(); g.fill();
    g.font = '600 11px system-ui, sans-serif'; g.textAlign = 'center'; g.textBaseline = 'middle';
    const x = a.tip[0] + ux * 10, y = a.tip[1] + uy * 10;
    if (G.size >= 48 && x >= 6 && y >= 6 && x < B.W - 6 && y < B.H - 6) g.fillText('xyz'[a.index], x, y);
  }
  g.globalAlpha = 1;
}
function drawGizmo() {
  const g = overlay.getContext('2d');
  g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, overlay.width, overlay.height);
  if (busy) return;
  const B = camBasis();
  if (!B.W || !B.H) return;
  g.setTransform(overlay.width / B.W, 0, 0, overlay.height / B.H, 0, 0);
  if (fb) return drawFootbridgeUI(g, B);
  const G = gizmoGeom(B);
  if (!G) return;
  drawControls(g, G, B);
  const active = (drag || hover)?.handle === 3;
  g.beginPath(); g.arc(G.c[0], G.c[1], active ? 10 : 8, 0, 2 * Math.PI);
  g.fillStyle = active ? '#ffffff' : 'rgba(255,255,255,0.92)'; g.fill();
  g.lineWidth = 2; g.strokeStyle = '#1d1d1f'; g.stroke();
}

// Only the pointer that grabbed the handle controls it. A second touch or a
// pen entering range must not change the drag's direction or finish it.
function resetPointer() {
  const id = drag?.id;
  drag = null; hover = null;
  overlayDirty = true; overlay.style.cursor = '';
  if (id !== undefined && overlay.hasPointerCapture(id)) overlay.releasePointerCapture(id);
}
function updateHover(e) {
  const h = pick(e, overlay.getBoundingClientRect());
  if (hover?.handle === h?.handle && hover?.axis === h?.axis) return;
  if (fb && h) selected = h.handle;
  hover = h; overlayDirty = true;
  overlay.style.cursor = !h ? '' : h.axis < 3 ? 'pointer' : 'move';
}
overlay.addEventListener('pointerdown', e => {
  if (!e.isPrimary || e.button !== 0 || drag || busy) return;
  autoOrbit = false;
  const r = overlay.getBoundingClientRect(), hit = pick(e, r);
  overlay.setPointerCapture(e.pointerId);
  selected = fb && hit ? hit.handle : -1;
  drag = { id: e.pointerId, handle: hit?.handle ?? null, p0: hit?.p, axis: hit?.axis,
    x: e.clientX, y: e.clientY, w: r.width, h: r.height };
  overlay.style.cursor = 'grabbing';
  overlayDirty = true;
});
// Coalesce high-rate input to one geometry update per frame. Flush on release,
// so two quick drags between frames still pick up at the right position.
function applyMotion(e) {
  drag.pending = null;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  if (drag.handle === null) {
    const s = 3.2 / drag.w;
    cam.az -= dx * s;
    cam.el = Math.min(1.45, Math.max(-0.3, cam.el + dy * s));
    drag.x = e.clientX; drag.y = e.clientY;
    pushCamera();
    return;
  }
  const ptr = M._tp_drag_position(drag.w, drag.h, ...drag.p0, drag.axis, dx, dy) >> 3;
  const p = M.HEAPF64.subarray(ptr, ptr + 3);
  if (fb) {
    if (!M._tp_fb_move(drag.handle === 100 ? -1 : drag.handle - 10, ...p)) return;
    refreshFB();
  } else [load.cx, load.cy, load.cz] = p;
  overlayDirty = true;
}
overlay.addEventListener('pointermove', e => {
  if (drag) {
    if (drag.id === e.pointerId) drag.pending = e;
  } else if (e.isPrimary && e.pointerType !== 'touch') updateHover(e);
});
function endPointer(e) {
  if (e.type !== 'blur' && drag?.id !== e.pointerId) return;
  if (e.type === 'pointerup') applyMotion(e);
  else if (drag?.pending) applyMotion(drag.pending);
  resetPointer();
  if (e.type === 'pointerup' && e.pointerType !== 'touch') updateHover(e);
}
for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) overlay.addEventListener(type, endPointer);
window.addEventListener('blur', endPointer);
overlay.addEventListener('pointerleave', e => { if (e.isPrimary && !drag) resetPointer(); });
overlay.addEventListener('wheel', e => {
  e.preventDefault();
  if (drag || busy) return;
  const dy = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? overlay.clientHeight : 1);
  cam.dist = Math.min(8, Math.max(1.4, cam.dist * Math.exp(dy * 0.001)));
  pushCamera();
  updateHover(e);
}, { passive: false });

$('toggle').addEventListener('click', () => {
  running = !running;
  M._tp_set_running(running ? 1 : 0);
  $('toggle').textContent = running ? 'Pause' : 'Run';
  $('toggle').classList.toggle('paused', !running);
  showStatus();
});
$('restart').addEventListener('click', () => { if (!busy) startScene(sceneIndex); });
sceneSel.addEventListener('change', () => {
  if (busy) return;
  const q = new URLSearchParams(location.search); q.set('scene', sceneSel.value); history.replaceState(null, '', '?' + q.toString());
  startScene(SCENES.findIndex(s => s.key === sceneSel.value));
});
init().catch(e => { console.error(e); fail('Error: ' + e.message); });
// for automated tests: the gizmo / footbridge screen geometry in CSS pixels of the stage
window.__gizmo = () => {
  const G = gizmoGeom(camBasis());
  return G && { handle: selected, c: G.c,
    tips: Object.fromEntries(G.axes.map(a => ['xyz'[a.index], a.vis >= 0.3 ? a.tip : null])),
    planes: Object.fromEntries(G.planes.map(p => [['yz', 'xz', 'xy'][p.index], p.vis ? [p.x, p.y] : null])) };
};
window.__footbridge = () => {
  if (!fb) return null;
  const handles = fbHandles(camBasis());
  return {
    points: fb.points.map(p => [...p]),
    clearBox: { ...fb.clearBox },
    handles: handles.filter(h => h.id !== 100).map(h => ({ index: h.id - 10, screen: h.screen.slice(0, 2) })),
    boxScreen: handles.find(h => h.id === 100)?.screen.slice(0, 2) ?? null,
    loadArrows: fb.loadArrows,
  };
};
