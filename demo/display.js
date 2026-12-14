// Shared controls for the standalone demos and the interactive post.
export const qs = new URLSearchParams(location.search);
export const $ = id => document.getElementById(id);
export const READBACK = qs.get('readback') === '1';

export function noWebGPU() {
  document.documentElement.classList.add('unavailable');
  $('msg').textContent = 'This demo needs WebGPU. Try a browser with WebGPU enabled.';
}

// Resizing a GPU canvas discards its image. Scale it with CSS and
// redraw only the controls at the new screen resolution.
export function watchOverlay(overlay, draw) {
  function resize() {
    const r = overlay.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(r.width * dpr)), h = Math.max(1, Math.round(r.height * dpr));
    if (w === overlay.width && h === overlay.height) return;
    overlay.width = w; overlay.height = h;
    draw();
  }
  resize();
  new ResizeObserver(resize).observe(overlay);
}

export function gridPicker(key, size, choices) {
  const select = $('res');
  if (!choices.includes(size)) choices.push(size);
  select.replaceChildren(...choices.map(n => new Option(key === 'n' ? `${2*n}×${n}×${n}` : `${2*n}×${n}`, n)));
  select.value = String(size);
  select.addEventListener('change', () => {
    const url = new URL(location.href);
    url.searchParams.set(key, select.value);
    location.assign(url);
  });
}

// Both standalone pages introduce the same model. The blog carries its own static copy.
const explanation = $('explain');
if (explanation) explanation.innerHTML = `
<h2>Where should the material go?</h2>
<p>I start with a deck, four footings and a load. How stiff can I make the bridge if I have to pay for material and surface area?</p>
<p><strong>Phase field.</strong> Each cell holds one number. Zero means air, one means solid. Changing those values lets holes open and braces merge. The surface cost discourages spindly branches.</p>
<p><strong>Multigrid.</strong> A brace changes how the bridge bends, which changes where the next brace would help. In 3D the full approximation scheme (FAS) updates shape and displacement together. A coarse grid can move a whole arch cheaply. Adding just the change to the fine grid preserves detail at the joints.</p>
<p><strong>The surrogate.</strong> Where would more material help most? Holding stresses fixed for one step lets me estimate this without solving the whole bridge again. I use that estimate to adjust individual cells in 3D and compare four step sizes in 2D.</p>
<p>Both run locally with WebGPU. As you drag, the 3D solver reuses the last shape and works mostly on the coarse grid. Let go and the fine details settle.</p>
`;
