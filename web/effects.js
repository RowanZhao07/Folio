/* BorderGlow pointer geometry is adapted from the React Bits source supplied by
 * the user. This is a native DOM integration, with no React dependency.
 * The stipple texture and reveal are original Folio implementations inspired by
 * the publicly described effects; no React Bits Pro source is bundled. */
'use strict';
(() => {
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const lit = new Set();
  let frame = 0;
  let point;
  function clearEdges() {
    point = null;
    for (const card of lit) card.style.removeProperty('--edge-light');
    lit.clear();
  }
  function paintEdges() {
    frame = 0;
    if (!point) return;
    const {x, y} = point;
    const nearby = new Set();
    for (const card of document.querySelectorAll('.border-glow-card')) {
      const r = card.getBoundingClientRect();
      if (!r.width || !r.height) continue;
      const inset = Math.min(x - r.left, r.right - x, y - r.top, r.bottom - y);
      if (inset < -30 || inset > 60) continue;
      nearby.add(card);
      card.style.setProperty('--edge-x', (x - r.left) + 'px');
      card.style.setProperty('--edge-y', (y - r.top) + 'px');
      card.style.setProperty('--edge-light', (1 - Math.abs(inset) / (inset < 0 ? 30 : 60)).toFixed(2));
    }
    for (const card of lit) if (!nearby.has(card)) card.style.removeProperty('--edge-light');
    lit.clear();
    for (const card of nearby) lit.add(card);
  }
  document.addEventListener('pointermove', event => {
    if (reduced.matches || event.pointerType === 'touch' || event.target.closest('dialog, .picker-menu')) {
      clearEdges();
      return;
    }
    point = {x:event.clientX, y:event.clientY};
    if (!frame) frame = requestAnimationFrame(paintEdges);
  }, {passive:true});
  document.addEventListener('pointerout', event => { if (!event.relatedTarget) clearEdges(); });
  window.addEventListener('blur', clearEdges);
  reduced.addEventListener('change', clearEdges);
  const canvas = document.getElementById('stipple-noise');
  if (!canvas) return;
  const context = canvas.getContext('2d', {alpha: true});
  if (!context) return;
  // A static high-density grain is rendered once per viewport change. The slow
  // gradient underneath is composited by CSS, avoiding per-frame canvas work.
  let resizeTimer;
  const draw = () => {
    canvas.width = Math.min(innerWidth, 1920);
    canvas.height = Math.min(innerHeight, 1200);
    const pixels = context.createImageData(canvas.width, canvas.height);
    let seed = 13579;
    for (let i = 0; i < pixels.data.length; i += 4) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      const light = seed & 1 ? 255 : 35;
      pixels.data[i] = light; pixels.data[i + 1] = light; pixels.data[i + 2] = light;
      pixels.data[i + 3] = (seed >>> 24) < 88 ? 34 : 0;
    }
    context.putImageData(pixels, 0, 0);
  };
  draw();
  addEventListener('resize', () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(draw, 180); });
  const syncMotion = () => document.documentElement.classList.toggle('reduce-effects', reduced.matches);
  reduced.addEventListener('change', syncMotion); syncMotion();
})();
