/* BorderGlow pointer geometry is adapted from the React Bits source supplied by
 * the user. This is a native DOM integration, with no React dependency.
 */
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
  document.addEventListener('scroll', () => {
    if (point && !frame) frame = requestAnimationFrame(paintEdges);
  }, {capture:true, passive:true});
  window.addEventListener('blur', clearEdges);
  reduced.addEventListener('change', clearEdges);
})();
