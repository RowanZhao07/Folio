'use strict';

// Menus live beside the workspace so a long manual list can scroll independently.
function bindPicker(button, options, change) {
  const menu = document.getElementById(button.getAttribute('aria-controls'));

  function close(restoreFocus = false) {
    menu.hidden = true;
    button.setAttribute('aria-expanded', 'false');
    if (restoreFocus) button.focus({preventScroll: true});
  }

  function place() {
    if (menu.hidden) return;
    const anchor = button.getBoundingClientRect();
    const above = anchor.top - 12;
    const below = innerHeight - anchor.bottom - 12;
    const useAbove = below < Math.min(menu.scrollHeight + 2, 300) && above > below;
    menu.style.maxHeight = Math.max(44, Math.min(330, useAbove ? above : below)) + 'px';
    const left = Math.max(8, Math.min(anchor.left, innerWidth - menu.offsetWidth - 8));
    menu.style.left = left + 'px';
    menu.style.top = (useAbove ? anchor.top - menu.offsetHeight - 5 : anchor.bottom + 5) + 'px';
  }

  function open() {
    if (button.disabled) return;
    const items = options();
    menu.innerHTML = items.map(item => `
      <button type="button" role="menuitemradio" tabindex="-1" data-value="${esc(item.id)}"
        aria-checked="${item.id === button.value}" ${item.available === false ? 'disabled' : ''}>
        <span>${esc(item.label)}</span><small>${esc(item.available === false ? '未就绪' : item.parameters || '')}</small>${icon('check')}
      </button>`).join('');
    menu.hidden = false;
    button.setAttribute('aria-expanded', 'true');
    place();
    const selected = menu.querySelector('[aria-checked=true]:enabled') || menu.querySelector('button:enabled');
    selected?.focus({preventScroll: true});
    selected?.scrollIntoView({block: 'nearest'});
  }

  button.onclick = () => menu.hidden ? open() : close(true);
  button.onkeydown = event => {
    if (['ArrowDown', 'ArrowUp'].includes(event.key)) { event.preventDefault(); open(); }
  };
  menu.onkeydown = event => {
    if (event.key === 'Escape' || event.key === 'Tab') {
      if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); }
      close(true);
      return;
    }
    const items = Array.from(menu.querySelectorAll('button:enabled'));
    const index = items.indexOf(document.activeElement);
    let next;
    switch (event.key) {
      case 'ArrowDown': next = (index + 1) % items.length; break;
      case 'ArrowUp': next = (index + items.length - 1) % items.length; break;
      case 'Home': next = 0; break;
      case 'End': next = items.length - 1; break;
      default: return;
    }
    event.preventDefault();
    items[next].focus({preventScroll: true});
    items[next].scrollIntoView({block: 'nearest'});
  };
  menu.onclick = event => {
    const item = event.target.closest('button:enabled');
    if (!item) return;
    close(true);
    if (button.value === item.dataset.value) return;
    button.value = item.dataset.value;
    change();
  };
  function closeOutside(event) {
    if (!menu.hidden && !button.contains(event.target) && !menu.contains(event.target)) close();
  }
  document.addEventListener('pointerdown', closeOutside);
  document.addEventListener('focusin', closeOutside);
  document.addEventListener('scroll', event => { if (!menu.contains(event.target)) place(); }, true);
  window.addEventListener('resize', place);
  return close;
}
