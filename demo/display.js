// Shared controls for the standalone demos and the interactive post.
export const qs = new URLSearchParams(location.search);
export const $ = id => document.getElementById(id);
export const READBACK = qs.get('readback') === '1';

export function noWebGPU() {
  document.documentElement.classList.add('unavailable');
  $('msg').textContent = 'This demo needs WebGPU. Try a browser with WebGPU enabled.';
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

// Some drivers support WebGPU compute but lose the device presenting the
// first frame. Retry once with an offscreen texture and a regular canvas.
export function retryDisplay() {
  if (qs.has('readback')) return false;
  const url = new URL(location.href);
  url.searchParams.set('readback', '1');
  location.replace(url);
  return true;
}
