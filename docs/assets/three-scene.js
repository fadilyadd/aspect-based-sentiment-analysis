/* Fadeil Iyad Rofid — Three.js 3D scene
 * Floating particles + wireframe icosahedron in hero background.
 * Pointer-reactive, scroll-reactive, prefers-reduced-motion respected.
 */

import * as THREE from 'three';

const canvas = document.getElementById('three-canvas');
if (!canvas) {
  console.warn('three-canvas not found');
} else {
  const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  const scene = new THREE.Scene();
  scene.background = null;

  const camera = new THREE.PerspectiveCamera(
    75,
    window.innerWidth / window.innerHeight,
    0.1,
    100
  );
  camera.position.set(0, 0, 5);

  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    alpha: true,
    powerPreference: 'high-performance',
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(window.innerWidth, window.innerHeight, false);
  renderer.setClearColor(0x000000, 0);
  /* fix: set canvas CSS size so aspect ratio matches drawing buffer */
  canvas.style.width  = window.innerWidth  + 'px';
  canvas.style.height = window.innerHeight + 'px';

  /* === Lights === */
  const ambient = new THREE.AmbientLight(0xffffff, 0.6);
  scene.add(ambient);
  const point1 = new THREE.PointLight(0xffffff, 0.8, 50);
  point1.position.set(5, 5, 5);
  scene.add(point1);
  const point2 = new THREE.PointLight(0xf5f5f3, 0.4, 50);
  point2.position.set(-5, -3, 3);
  scene.add(point2);

  /* === Wireframe icosahedron — the centerpiece === */
  const icoGeometry = new THREE.IcosahedronGeometry(2.6, 1);
  const icoMaterial = new THREE.MeshStandardMaterial({
    color: 0xf5f5f3,
    metalness: 0.4,
    roughness: 0.3,
    wireframe: true,
    transparent: true,
    opacity: 0.18,
  });
  const icosahedron = new THREE.Mesh(icoGeometry, icoMaterial);
  icosahedron.position.set(2.5, -0.3, -2);
  scene.add(icosahedron);

  /* === Floating particles === */
  const PARTICLE_COUNT = 600;
  const particleGeometry = new THREE.BufferGeometry();
  const positions = new Float32Array(PARTICLE_COUNT * 3);
  const colors = new Float32Array(PARTICLE_COUNT * 3);

  const colorPalette = [
    new THREE.Color(0x0c0c0d),
    new THREE.Color(0x4a4a4a),
    new THREE.Color(0x2a9d8f),
  ];

  for (let i = 0; i < PARTICLE_COUNT; i++) {
    const i3 = i * 3;
    positions[i3] = (Math.random() - 0.5) * 18;
    positions[i3 + 1] = (Math.random() - 0.5) * 12;
    positions[i3 + 2] = (Math.random() - 0.5) * 10;

    const color = colorPalette[Math.floor(Math.random() * colorPalette.length)];
    colors[i3] = color.r;
    colors[i3 + 1] = color.g;
    colors[i3 + 2] = color.b;
  }

  particleGeometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  particleGeometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));

  const particleMaterial = new THREE.PointsMaterial({
    size: 0.04,
    sizeAttenuation: true,
    vertexColors: true,
    transparent: true,
    opacity: 0.7,
  });

  const particles = new THREE.Points(particleGeometry, particleMaterial);
  scene.add(particles);

  /* === Pointer interaction === */
  const pointer = { x: 0, y: 0, targetX: 0, targetY: 0 };
  window.addEventListener('pointermove', (e) => {
    pointer.targetX = (e.clientX / window.innerWidth - 0.5) * 2;
    pointer.targetY = (e.clientY / window.innerHeight - 0.5) * 2;
  });

  /* === Scroll: just track, no drift. Parallax done via camera only. === */
  let scrollY = 0;
  window.addEventListener('scroll', () => { scrollY = window.scrollY; }, { passive: true });

  /* === Resize === */
  window.addEventListener('resize', () => {
    const w = window.innerWidth, h = window.innerHeight;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
    canvas.style.width  = w + 'px';
    canvas.style.height = h + 'px';
  });

  /* === Animate === */
  const clock = new THREE.Clock();
  let raf = 0;

  function animate() {
    raf = requestAnimationFrame(animate);
    const t = clock.getElapsedTime();

    /* Pointer easing */
    pointer.x += (pointer.targetX - pointer.x) * 0.05;
    pointer.y += (pointer.targetY - pointer.y) * 0.05;

    if (!prefersReduced) {
      /* Rotate icosahedron — gentle float + pointer reactive */
      icosahedron.rotation.x = t * 0.15 + pointer.y * 0.3;
      icosahedron.rotation.y = t * 0.2 + pointer.x * 0.3;
      icosahedron.position.y = -0.3 + Math.sin(t * 0.5) * 0.2;

      /* Particles: subtle breathing, no scroll drift */
      particles.rotation.y = t * 0.02;
      particles.rotation.x = Math.sin(t * 0.1) * 0.05 + pointer.y * 0.1;
    }

    /* Camera parallax: pointer + gentle scroll parallax */
    camera.position.x = pointer.x * 0.4;
    camera.position.y = -pointer.y * 0.3;
    camera.lookAt(0, 0, 0);

    renderer.render(scene, camera);
  }

  /* Only render when hero is visible (perf) */
  const heroObserver = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
      if (entry.isIntersecting) {
        if (!raf) animate();
      } else {
        if (raf) {
          cancelAnimationFrame(raf);
          raf = 0;
        }
      }
    });
  }, { threshold: 0 });
  heroObserver.observe(canvas);
}
