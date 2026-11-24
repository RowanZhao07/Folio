/* BorderGlow pointer geometry is adapted from the React Bits source supplied by
 * the user. This is a native DOM integration, with no React dependency.
 * The stipple texture and reveal are original Folio implementations inspired by
 * the publicly described effects; no React Bits Pro source is bundled. */
'use strict';
(() => {
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  let frame = 0, target = null, x = 0, y = 0;
  document.addEventListener('pointermove', event => {
    const card = event.target.closest('.border-glow-card');
    if (target && target !== card) target.style.setProperty('--edge-proximity', '0');
    target = card;
    if (!card || event.pointerType === 'touch') return;
    x = event.clientX; y = event.clientY;
    if (frame) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      if (!target) return;
      const rect = target.getBoundingClientRect();
      const dx = x - rect.left - rect.width / 2;
      const dy = y - rect.top - rect.height / 2;
      const edge = Math.min(1, Math.max(Math.abs(dx) / (rect.width / 2), Math.abs(dy) / (rect.height / 2)));
      const angle = (Math.atan2(dy, dx) * 180 / Math.PI + 450) % 360;
      target.style.setProperty('--edge-proximity', String(edge * 100));
      target.style.setProperty('--cursor-angle', `${angle}deg`);
    });
  }, {passive: true});
  document.addEventListener('pointerout', event => {
    if (!event.relatedTarget && target) target.style.setProperty('--edge-proximity', '0');
  });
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
