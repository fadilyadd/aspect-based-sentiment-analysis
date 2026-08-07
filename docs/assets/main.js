/* Fadil Iyad Rofid — Portfolio main.js */
/* Loads projects.json, renders cards with category tags, GSAP animations */

(async function () {
  'use strict';

  const mlGrid = document.getElementById('ml-grid');
  const nlpGrid = document.getElementById('nlp-grid');

  if (!mlGrid || !nlpGrid) return;

  let data;
  try {
    const res = await fetch('projects.json');
    if (!res.ok) throw new Error('HTTP ' + res.status);
    data = await res.json();
  } catch (err) {
    console.error('Failed to load projects.json:', err);
    mlGrid.innerHTML = '<p style="color:#999">Failed to load project list.</p>';
    return;
  }

  function escapeHtml(s) {
    return String(s || '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function renderCard(p) {
    const tags = [];
    if (p.category) tags.push(`<span class="tag tag--category">${escapeHtml(p.category)}</span>`);
    if (p.port) tags.push(`<span class="tag">:${p.port}</span>`);
    if (p.interactive) tags.push('<span class="tag tag--interactive">Interactive</span>');

    const desc = p.description ? escapeHtml(p.description) : 'ML project.';
    const href = `https://github.com/fadilyadd/portfolio/tree/main/${p.path}`;

    return `
      <a class="project-card reveal" href="${href}" target="_blank" rel="noopener">
        <div class="project-name">${escapeHtml(p.name)}</div>
        <div class="project-desc">${desc}</div>
        <div class="project-meta">${tags.join('')}</div>
      </a>`;
  }

  mlGrid.innerHTML = data.ml.map(renderCard).join('');
  nlpGrid.innerHTML = data.nlp.map(renderCard).join('');

  function setupAnimations() {
    if (typeof gsap === 'undefined') {
      document.querySelectorAll('.reveal').forEach(el => {
        el.style.opacity = '1';
        el.style.transform = 'none';
      });
      return;
    }

    gsap.registerPlugin(ScrollTrigger);

    gsap.from('.hero-title .line', {
      yPercent: 100,
      duration: 1.0,
      ease: 'power3.out',
      stagger: 0.12,
    });
    gsap.from('.hero-tagline, .hero-meta, .scroll-cue', {
      opacity: 0,
      y: 20,
      duration: 0.8,
      delay: 0.6,
      stagger: 0.1,
      ease: 'power2.out',
    });

    gsap.utils.toArray('.reveal').forEach((el, i) => {
      gsap.to(el, {
        opacity: 1,
        y: 0,
        duration: 0.6,
        ease: 'power2.out',
        scrollTrigger: {
          trigger: el,
          start: 'top 92%',
          toggleActions: 'play none none none',
        },
        delay: (i % 8) * 0.04,
      });
    });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', setupAnimations);
  } else {
    setupAnimations();
  }
})();
