/* Fadil Iyad Rofid — main.js
 * Scroll animations (lannino-style):
 *   - Loading screen: progress bar → fade out
 *   - Hero entrance: wipe from bottom (fires after loader)
 *   - Hero exit: gentle fade on scroll
 *   - Cursor: GPU translate3d, touch-safe
 *   - Gallery: per-photo parallax depth + unison drift (pinned)
 *   - Section titles: letter-by-letter clip-path wipe (pre-hidden)
 *   - Project cards: alternating slide-in
 *   - Selected Works: index-style list render
 *   - ScrollTrigger.refresh() after async render
 */

(function () {
  'use strict';

  /* ---- Loading Screen ---- */
  var loader = document.getElementById('loader');
  var loaderFill = document.getElementById('loader-fill');
  function setProgress(p) { if (loaderFill) loaderFill.style.width = (p * 100) + '%'; }
  function hideLoader() {
    if (!loader) return;
    setProgress(1);
    requestAnimationFrame(function () {
      loader.classList.add('done');
      setTimeout(function () { loader.style.display = 'none'; }, 700);
    });
  }

  var prog = 0;
  var progTimer = setInterval(function () {
    prog = Math.min(prog + Math.random() * 0.15, 0.7);
    setProgress(prog);
  }, 80);
  // Start logo animation early
  var logo = document.getElementById('loader-logo');
  if (logo) setTimeout(function () { logo.classList.add('loaded'); }, 80);

  /* ---- Hero entrance: called after loader done ---- */
  function triggerHeroEntrance() {
    if (typeof gsap === 'undefined') {
      var hi = document.querySelector('.hero-inner');
      if (hi) hi.style.opacity = '1';
      return;
    }
    gsap.set('.hero-inner', { opacity: 0 });
    gsap.to('.hero-inner', { opacity: 1, duration: 0.4, ease: 'power2.out' });
    gsap.set('.hero-title .line > span', { yPercent: 110 });
    gsap.to('.hero-title .line > span', {
      yPercent: 0, duration: 1.0, ease: 'power3.out', stagger: 0.14, delay: 0.1,
    });
    gsap.from('.hero-meta, .hero-keywords, .hero-tagline, .hero-actions, .hero-stats', {
      opacity: 0, y: 16, duration: 0.6, stagger: 0.06, ease: 'expo.out', delay: 0.3,
    });
  }

  window.addEventListener('load', function () {
    clearInterval(progTimer);
    setProgress(1);
    setTimeout(function () {
      hideLoader();
      setTimeout(triggerHeroEntrance, 700);
    }, 600);
  });

  /* ---- Utilities ---- */
  function esc(s) {
    return String(s || '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }

  function splitToSpans(el, wrapper) {
    var text = el.textContent.trim();
    el.textContent = '';
    var frag = document.createDocumentFragment();
    text.split('').forEach(function (ch) {
      var span = document.createElement(wrapper || 'span');
      span.textContent = ch === ' ' ? '\u00A0' : ch;
      span.style.display = 'inline-block';
      frag.appendChild(span);
    });
    el.appendChild(frag);
    return el.querySelectorAll(wrapper || 'span');
  }

  /* ---- Project cards: async render ---- */
  var mlGrid  = document.getElementById('ml-grid');
  var nlpGrid = document.getElementById('nlp-grid');
  var swList  = document.getElementById('selected-works-list');

  if (mlGrid && nlpGrid) {
    fetch('projects.json')
      .then(function (res) { if (!res.ok) throw new Error('HTTP ' + res.status); return res.json(); })
      .then(function (data) {
        function card(p) {
          var tags = [];
          if (p.category)    tags.push('<span class="project-category">' + esc(p.category) + '</span>');
          if (p.port)        tags.push('<span class="project-port">:' + p.port + '</span>');
          if (p.interactive) tags.push('<span class="project-interactive-dot"></span>');
          var href = p.href
            ? p.href
            : 'https://github.com/fadilyadd/portfolio/tree/main/' + p.path;
          return '<a class="project-card scrub" href="' + href + '" target="_blank" rel="noopener">\
            <div class="project-card-top">' + tags.join('') + '</div>\
            <div class="project-name">' + esc(p.name) + '</div>\
            <div class="project-desc">' + (p.description ? esc(p.description) : '') + '</div>\
            <svg class="project-arrow" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M5 12h14M12 5l7 7-7 7"/></svg>\
          </a>';
        }

        /* ---- Selected Works: pick 4-6 impressive projects, render as index list ---- */
        var swNames = [
          '01-rag-knowledge-base-qa',
          'emotion-detection-ibm',
          '05-movie-recommender',
          '04-stock-forecasting',
          'chatbot-open-domain',
        ];
        var swItems = [];
        function addSw(p, idx, section) {
          var href = p.href
            ? p.href
            : 'https://github.com/fadilyadd/portfolio/tree/main/' + p.path;
          var num = String(idx + 1).padStart(2, '0');
          var cat = esc(p.category || section);
          var meta = cat;
          swItems.push(
            '<a class="sw-item scrub" href="' + href + '" target="_blank" rel="noopener">\
              <span class="sw-num">' + num + '</span>\
              <span class="sw-name">' + esc(p.name) + '</span>\
              <span class="sw-meta">' + meta + '</span>\
              <svg class="sw-arrow" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M5 12h14M12 5l7 7-7 7"/></svg>\
            </a>'
          );
        }

        var swIdx = 0;
        swNames.forEach(function (name) {
          var found = null;
          data.ml.forEach(function (p) { if (p.name === name) found = { p: p, section: 'ML' }; });
          data.nlp.forEach(function (p) { if (p.name === name) found = { p: p, section: 'NLP' }; });
          if (found) { addSw(found.p, swIdx, found.section); swIdx++; }
        });

        if (swList && swItems.length) {
          swList.innerHTML = swItems.join('');
        }

        mlGrid.innerHTML  = data.ml.map(card).join('');
        nlpGrid.innerHTML = data.nlp.map(card).join('');

        if (typeof ScrollTrigger !== 'undefined') {
          setupProjectCards();
          setupSelectedWorks();
          ScrollTrigger.refresh();
        }
      })
      .catch(function (err) { console.error('Failed to load projects.json:', err); });
  }

  /* ---- Cursor ---- */
  var cursorEl = document.getElementById('cursor');
  if (cursorEl &&
      window.matchMedia('(pointer: fine)').matches &&
      window.matchMedia('(hover: hover)').matches) {
    var mx = -100, my = -100, cx = -100, cy = -100;
    var vx = 0, vy = 0; // velocity for spring
    document.addEventListener('mousemove', function (e) { mx = e.clientX; my = e.clientY; });
    (function tick() {
      /* Spring physics: stiffness=0.15, damping=0.75 → smooth + slight overshoot */
      vx += (mx - cx) * 0.15;
      vy += (my - cy) * 0.15;
      vx *= 0.75;
      vy *= 0.75;
      cx += vx;
      cy += vy;
      cursorEl.style.transform = 'translate3d(' + cx + 'px,' + cy + 'px,0)';
      requestAnimationFrame(tick);
    })();
    document.addEventListener('mouseover',  function (e) { if (e.target.closest('a,button,.project-card,.btn,.pill,.sw-item,.cert-card')) cursorEl.classList.add('hovering'); });
    document.addEventListener('mouseout',   function (e) { if (e.target.closest('a,button,.project-card,.btn,.pill,.sw-item,.cert-card')) cursorEl.classList.remove('hovering'); });
    document.addEventListener('mousedown',  function ()  { cursorEl.classList.add('cursor-clicking'); });
    document.addEventListener('mouseup',    function ()  { cursorEl.classList.remove('cursor-clicking'); });
    document.addEventListener('mouseleave', function ()  { cursorEl.style.opacity = '0'; });
    document.addEventListener('mouseenter', function ()  { cursorEl.style.opacity = '1'; });
  }

  /* ---- Lightbox ---- */
  var lightbox = document.getElementById('lightbox');
  var lightboxImg = document.getElementById('lightbox-img');
  document.querySelectorAll('[data-lightbox]').forEach(function (link) {
    link.addEventListener('click', function (e) {
      e.preventDefault();
      var src = link.getAttribute('href');
      if (lightboxImg && src) {
        lightboxImg.src = src;
        lightboxImg.alt = link.querySelector('.cert-name') ? link.querySelector('.cert-name').textContent : 'Certificate';
        lightbox.removeAttribute('hidden');
        document.body.style.overflow = 'hidden';
      }
    });
  });
  if (lightbox) {
    lightbox.addEventListener('click', function (e) {
      if (e.target === lightbox || e.target.classList.contains('lightbox-close')) {
        lightbox.setAttribute('hidden', '');
        document.body.style.overflow = '';
      }
    });
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' && !lightbox.hasAttribute('hidden')) {
        lightbox.setAttribute('hidden', '');
        document.body.style.overflow = '';
      }
    });
  }

  /* ---- Counters ---- */
  if (!window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (!e.isIntersecting) return;
        io.unobserve(e.target);
        var el = e.target, target = parseInt(el.dataset.count, 10), suffix = el.dataset.suffix || '';
        var start = performance.now();
        (function tick(now) {
          var t = Math.min(1, (now - start) / 1200);
          el.textContent = Math.round((1 - Math.pow(1 - t, 3)) * target) + suffix;
          if (t < 1) requestAnimationFrame(tick);
        })(performance.now());
      });
    }, { threshold: 0.4 });
    document.querySelectorAll('.hero-stats dd[data-count]').forEach(function (c) { io.observe(c); });
  }

  /* ===================================================
     ANIMATIONS
  =================================================== */
  function setup() {
    if (typeof gsap === 'undefined') return;
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;

    gsap.registerPlugin(ScrollTrigger);
    if (typeof ScrollSmoother !== 'undefined') {
      gsap.registerPlugin(ScrollSmoother);
      ScrollSmoother.create({ effects: true, smooth: true });
    }
    gsap.ticker.lagSmoothing(false);

    /* ---- HERO: gentle exit on scroll ---- */
    gsap.timeline({
      scrollTrigger: {
        trigger: '.hero',
        start: 'top top',
        end: 'bottom top',
        scrub: true,
      }
    }).to('.hero-title', { opacity: 0.2, scale: 0.97, ease: 'none' })
      .to('.hero-meta, .hero-keywords', { opacity: 0, y: -20, ease: 'none' }, 0)
      .to('.hero-tagline, .hero-actions', { opacity: 0, y: -16, ease: 'none' }, 0.1);

    /* ---- GALLERY (pinned) ---- */
    var gallery = document.querySelector('.gallery-top');
    if (gallery) {
      var items = gallery.querySelectorAll('.gallery-item');

      var gt = gsap.timeline({
        scrollTrigger: {
          trigger: gallery,
          start: 'top top',
          end: '+=900',
          scrub: true,
          pin: true,
          pinSpacing: true,
          anticipatePin: 1,
          refreshPriority: 1,
          invalidateOnRefresh: true,
        }
      });

      gt.to(items, {
        y: function (i) { return -(40 + i * 20); },
        ease: 'none',
        duration: 0.70
      }, 0.12);
      gt.to(items, { opacity: 0, scale: 0.96, ease: 'none', duration: 0.30 }, 0.65);

      var caption = gallery.querySelector('.gallery-caption-text');
      if (caption) {
        gsap.set(caption, { clipPath: 'inset(0 100% 0 0)' });
        gt.to(caption, { clipPath: 'inset(0 0% 0 0)', ease: 'none', duration: 0.3 }, 0.04);
      }
    }

    /* ---- SELECTED WORKS: staggered entrance ---- */
    var swSection = document.querySelector('.selected-works');
    if (swSection) {
      var swTitle = swSection.querySelector('.sw-title');
      if (swTitle) {
        var spans = splitToSpans(swTitle, 'span');
        gsap.set(spans, { clipPath: 'inset(0 100% 0 0)' });
        ScrollTrigger.create({
          trigger: swSection,
          start: 'top 90%',
          onEnter: function () {
            gsap.to(spans, {
              clipPath: 'inset(0 0% 0 0)',
              ease: 'none',
              stagger: 0.03,
              duration: 0.7,
            });
          },
          once: true,
        });
      }

      var swAll = swSection.querySelector('.sw-all');
      if (swAll) {
        gsap.from(swAll, {
          opacity: 0, x: 16, duration: 0.4,
          scrollTrigger: { trigger: swSection, start: 'top 85%' },
        });
      }
    }

    /* ---- SECTION TITLES: letter-by-letter wipe ---- */
    document.querySelectorAll('.section-head').forEach(function (head) {
      var title = head.querySelector('.section-title');
      var meta  = head.querySelector('.section-meta');
      if (!title) return;

      var spans = splitToSpans(title, 'span');
      gsap.set(spans, { clipPath: 'inset(0 100% 0 0)' });
      ScrollTrigger.create({
        trigger: head,
        start: 'top 95%',
        onEnter: function () {
          gsap.to(spans, {
            clipPath: 'inset(0 0% 0 0)',
            ease: 'none',
            stagger: 0.025,
            duration: 0.8,
          });
        },
        once: true,
      });

      if (meta) {
        gsap.from(meta, {
          opacity: 0, y: 8, duration: 0.4,
          scrollTrigger: { trigger: head, start: 'top 78%' },
        });
      }
    });
  }

  /* Project cards — alternating slide-in */
  function setupProjectCards() {
    if (typeof gsap === 'undefined') return;
    var isTouch = window.matchMedia('(hover: none), (pointer: coarse)').matches;
    document.querySelectorAll('.project-grid').forEach(function (grid) {
      var cards = grid.querySelectorAll('.scrub');
      if (!cards.length) return;

      if (isTouch) {
        gsap.set(cards, { opacity: 0 });
        gsap.to(cards, { opacity: 1, duration: 0.3, stagger: 0.05 });
        return;
      }

      gsap.set(cards, { opacity: 0, x: function (i) { return (i % 2 === 0) ? -60 : 60; } });
      gsap.to(cards, {
        opacity: 1,
        x: 0,
        ease: 'power3.out',
        stagger: 0.04,
        duration: 0.5,
        scrollTrigger: {
          trigger: cards,
          start: 'top bottom',
          toggleActions: 'play none none reverse',
        },
      });
    });
  }

  /* Selected works items — staggered entrance */
  function setupSelectedWorks() {
    if (typeof gsap === 'undefined') return;
    var swItems = document.querySelectorAll('.sw-item');
    if (!swItems.length) return;

    var isTouch = window.matchMedia('(hover: none), (pointer: coarse)').matches;
    if (isTouch) {
      gsap.set(swItems, { opacity: 0 });
      gsap.to(swItems, { opacity: 1, duration: 0.3, stagger: 0.04 });
      return;
    }

    gsap.set(swItems, { opacity: 0, y: 16 });
    gsap.to(swItems, {
      opacity: 1,
      y: 0,
      ease: 'power2.out',
      stagger: 0.07,
      duration: 0.5,
      scrollTrigger: {
        trigger: swItems[0],
        start: 'top 85%',
        toggleActions: 'play none none reverse',
      },
    });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', setup);
  } else {
    setup();
  }
})();
