/* Fadil Iyad Rofid — Photo marquee along SVG path (vanilla JS)
 * Reads the <path id="hero-marquee-path"> in hero, places 14 photos
 * (photos-brain/photo-N.jpg) along it using native CSS offset-path.
 * Animation: rAF loop, configurable baseVelocity, hover slowdown, drag.
 * ponytail: native offset-path avoids motion library — 0 deps, 96%+ browser support.
 */

const PHOTOS = 14;
const REPEAT = 3; // mirror React demo default
const BASE_VELOCITY = 8; // % per second
const PHOTO_W = 56; // px (small thumbnails per demo w-14)
const PHOTO_H = 90;
const PATH_SELECTOR = '#hero-marquee-path';
const CONTAINER_ID = 'hero-marquee-photos';

function init() {
  const pathEl = document.querySelector(PATH_SELECTOR);
  const container = document.getElementById(CONTAINER_ID);
  if (!pathEl || !container) return;

  const d = pathEl.getAttribute('d');
  if (!d) return;

  // Build photo items (REPEAT * PHOTOS, evenly spaced along path)
  const total = PHOTOS * REPEAT;
  const frag = document.createDocumentFragment();

  for (let i = 0; i < total; i++) {
    const photoIdx = (i % PHOTOS) + 1;
    const div = document.createElement('div');
    div.className = 'hero-marquee-photo';
    div.style.cssText = `
      position: absolute;
      top: 0; left: 0;
      width: ${PHOTO_W}px;
      height: ${PHOTO_H}px;
      offset-path: path('${d}');
      offset-rotate: 0deg;
      will-change: offset-distance;
      backface-visibility: hidden;
      transform: translate(-50%, 200%);
      pointer-events: auto;
      cursor: grab;
    `;
    div.dataset.idx = String(i);

    const img = document.createElement('img');
    img.src = `assets/photos-brain/photo-${photoIdx}.jpg`;
    img.alt = '';
    img.loading = 'lazy';
    img.draggable = false;
    img.style.cssText = `
      width: 100%; height: 100%;
      object-fit: cover;
      filter: grayscale(100%) contrast(1.05);
      display: block;
      border-radius: 2px;
      transition: transform 0.3s ease;
    `;

    div.appendChild(img);
    frag.appendChild(div);
  }
  container.appendChild(frag);

  // Animation state
  const items = Array.from(container.querySelectorAll('.hero-marquee-photo'));
  const itemCount = items.length;
  let offsetPct = 0; // global progress in [0, 100)
  let lastT = performance.now();
  let isHovered = false;
  let isDragging = false;
  let dragVelocity = 0;
  let lastPointer = { x: 0, y: 0 };

  // Wrap helper (same as React demo)
  const wrap = (min, max, v) => {
    const range = max - min;
    return ((((v - min) % range) + range) % range) + min;
  };

  // Each item gets offset = (itemOffset + baseOffset) wrapped
  const applyOffsets = (baseOffset) => {
    for (let i = 0; i < itemCount; i++) {
      const position = (i * 100) / itemCount;
      const wrapped = wrap(0, 100, baseOffset + position);
      items[i].style.offsetDistance = `${wrapped}%`;
    }
  };
  applyOffsets(0);

  // Pointer drag handlers
  container.addEventListener('pointerdown', (e) => {
    const target = e.target.closest('.hero-marquee-photo');
    if (!target) return;
    target.setPointerCapture(e.pointerId);
    target.style.cursor = 'grabbing';
    isDragging = true;
    dragVelocity = 0;
    lastPointer = { x: e.clientX, y: e.clientY };
  });
  container.addEventListener('pointermove', (e) => {
    if (!isDragging) return;
    const target = e.target.closest('.hero-marquee-photo');
    if (!target) return;
    const dx = e.clientX - lastPointer.x;
    const delta = Math.abs(dx);
    const projected = dx >= 0 ? delta : -delta;
    // Sensitivity scaled: 0.1 in React demo maps to ~0.05% per px here
    dragVelocity = projected * 0.05;
    lastPointer = { x: e.clientX, y: e.clientY };
  });
  const endDrag = (e) => {
    if (!isDragging) return;
    const target = e.target.closest('.hero-marquee-photo');
    if (target) {
      target.releasePointerCapture(e.pointerId);
      target.style.cursor = 'grab';
    }
    isDragging = false;
  };
  container.addEventListener('pointerup', endDrag);
  container.addEventListener('pointercancel', endDrag);

  // Hover slowdown per item
  container.addEventListener('mouseover', (e) => {
    if (e.target.closest('.hero-marquee-photo')) {
      isHovered = true;
      e.target.closest('.hero-marquee-photo img').style.transform = 'scale(1.4)';
    }
  });
  container.addEventListener('mouseout', (e) => {
    if (e.target.closest('.hero-marquee-photo')) {
      isHovered = false;
      const img = e.target.closest('.hero-marquee-photo img');
      if (img) img.style.transform = '';
    }
  });

  // rAF loop
  const tick = (now) => {
    const dt = Math.min(now - lastT, 100); // clamp big gaps
    lastT = now;

    const hoverFactor = isHovered ? 0.3 : 1.0;

    if (isDragging) {
      offsetPct += dragVelocity;
      dragVelocity *= 0.9;
      if (Math.abs(dragVelocity) < 0.01) dragVelocity = 0;
    } else {
      offsetPct += BASE_VELOCITY * (dt / 1000) * hoverFactor;
      if (dragVelocity !== 0) {
        offsetPct += dragVelocity;
        dragVelocity *= 0.96; // decay
        if (Math.abs(dragVelocity) < 0.01) dragVelocity = 0;
      }
    }

    // wrap global progress
    offsetPct = wrap(0, 100, offsetPct);
    applyOffsets(offsetPct);

    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', init);
} else {
  init();
}