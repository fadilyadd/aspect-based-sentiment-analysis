/* Fadil Iyad Rofid — Three.js Neural Brain Scene v5
 * Photo stack = CT-scan axial slices of "brain" (7 portraits, grayscale)
 * Each slice = plane + wireframe border, offset on z so they layer like CT stack
 * Wireframe shell brain behind, teal neural particles
 */
import * as THREE from 'three';

const canvas = document.getElementById('three-canvas');
if (!canvas) { console.warn('three-canvas not found'); }
else {
  const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  const renderer = new THREE.WebGLRenderer({
    canvas, antialias: true, alpha: false,
    powerPreference: 'high-performance',
    preserveDrawingBuffer: true,
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setClearColor(0x0c0c0d, 1);
  renderer.setSize(window.innerWidth, window.innerHeight, false);
  canvas.style.width  = window.innerWidth  + 'px';
  canvas.style.height = window.innerHeight + 'px';

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.1, 100);
  camera.position.set(0, 0, 7.5);

  const pointer = { x: 0, y: 0, tx: 0, ty: 0 };
  window.addEventListener('pointermove', (e) => {
    pointer.tx = (e.clientX / window.innerWidth  - 0.5) * 2;
    pointer.ty = (e.clientY / window.innerHeight - 0.5) * 2;
  });
  let scrollY = 0;
  window.addEventListener('scroll', () => { scrollY = window.scrollY; }, { passive: true });
  window.addEventListener('resize', () => {
    const w = window.innerWidth, h = window.innerHeight;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
    canvas.style.width  = w + 'px';
    canvas.style.height = h + 'px';
  });

  /* ============================================================
     WIREFRAME BRAIN SHELL — single displaced sphere with sulci
     Rendered wireframe-only so slices inside show through
     ponytail: single mesh over 2 hemispheres — simpler and more reliably brain-shaped
  ============================================================ */
  function makeBrainShellGeo() {
    // Sphere displaced to brain silhouette: STRONG vertical elongation,
    // bilateral fissure at top (two hemispheres), small sulci texture,
    // narrow neck at bottom (brain stem).
    const geo = new THREE.IcosahedronGeometry(2.2, 4);
    const pos = geo.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const x0 = pos.getX(i), y0 = pos.getY(i), z0 = pos.getZ(i);
      const r = Math.sqrt(x0*x0 + y0*y0 + z0*z0);
      const phi = Math.atan2(z0, x0);
      const theta = Math.acos(Math.max(-1, Math.min(1, y0 / r)));

      // Base silhouette: pinched top/bottom, wider equator (egg-like)
      const baseR = 2.2 * (Math.sin(theta) * 0.65 + Math.sin(theta * 2) * 0.30);

      // Subtle sulci texture
      const sulci = Math.sin(theta * 5 + phi * 2.1) * 0.04
                  + Math.sin(theta * 9 + phi * 3.3) * 0.02;

      // Longitudinal fissure: deep groove down x=0 axis at TOP
      const inFissureZone = Math.abs(x0) < 0.22 && theta < Math.PI * 0.55 && theta > Math.PI * 0.15;
      const fissureDepth = inFissureZone ? -0.30 : 0;

      const finalR = baseR + sulci * 2.2 + fissureDepth;

      // Brain stem taper at bottom
      const stemTaper = theta > 2.3 ? 0.45 + (Math.PI - theta) * 0.7 : 1.0;

      // Position: strong vertical elongation (1.5x), narrow horizontal
      pos.setX(i, finalR * Math.sin(theta) * Math.cos(phi) * stemTaper * 0.85);
      pos.setY(i, finalR * Math.cos(theta) * 1.5);
      pos.setZ(i, finalR * Math.sin(theta) * Math.sin(phi) * stemTaper * 0.85);
    }
    pos.needsUpdate = true;
    geo.computeVertexNormals();
    return geo;
  }

  const brainShellGeo = makeBrainShellGeo();
  const disposables = [brainShellGeo]; // shared with slice loop below
  const brainShellMat = new THREE.MeshBasicMaterial({
    color: 0xf5f5f3, wireframe: true, transparent: true, opacity: 0.40,
    side: THREE.DoubleSide, depthWrite: false,
  });
  const brainShell = new THREE.Mesh(brainShellGeo, brainShellMat);
  scene.add(brainShell);

  /* ============================================================
     CT-SCAN SLICE STACK — 7 portrait slices INSIDE the brain shell
     X-spread tight (1.6) so they fit within brain radius (2.2)
     Z-stagger so they read as depth slices through brain volume
     ponytail: smaller slice footprint so the brain shell surrounds them
  ============================================================ */
  const NUM_SLICES = 7;
  const SLICE_W = 0.85;  // smaller — fits inside brain radius 2.2
  const SLICE_H = 1.15;  // portrait
  const X_SPREAD = 1.6;  // tight center cluster within brain width
  const Z_NEAR = 1.0;    // front slice (closest to camera)
  const Z_FAR  = -1.0;   // back slice (deepest in brain)
  const Y_CENTER = 0.0;

  // disposables array already declared above (brainShellGeo pushed)
  // Slice aspect: portrait photos displayed in portrait frame
  const slicePlaneGeo = new THREE.PlaneGeometry(SLICE_W, SLICE_H);
  disposables.push(slicePlaneGeo);

  const grayscaleFrag = `
    uniform sampler2D map;
    varying vec2 vUv;
    void main() {
      vec4 c = texture2D(map, vUv);
      float g = dot(c.rgb, vec3(0.299, 0.587, 0.114));
      gl_FragColor = vec4(vec3(g), 1.0);
    }
  `;
  const basicVert = `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `;
  function makeSliceMaterial(tex) {
    return new THREE.ShaderMaterial({
      uniforms: { map: { value: tex } },
      vertexShader: basicVert, fragmentShader: grayscaleFrag,
      side: THREE.DoubleSide, transparent: true,
    });
  }
  function makeFrameLines() {
    const box = new THREE.BoxGeometry(SLICE_W + 0.06, SLICE_H + 0.06, 0.025);
    disposables.push(box);
    const edges = new THREE.EdgesGeometry(box);
    disposables.push(edges);
    const mat = new THREE.LineBasicMaterial({
      color: 0xf5f5f3, transparent: true, opacity: 0.85,
    });
    return new THREE.LineSegments(edges, mat);
  }

  const sliceGroup = new THREE.Group();
  const slices = [];

  for (let i = 0; i < NUM_SLICES; i++) {
    const t = NUM_SLICES === 1 ? 0.5 : i / (NUM_SLICES - 1);
    const x = (t - 0.5) * X_SPREAD;
    // Z stagger: front-to-back through brain volume
    const z = Z_NEAR - t * (Z_NEAR - Z_FAR);
    // Slight yaw so slices angle inward (more contained look)
    const yaw = -(t - 0.5) * 0.20;
    // Small pitch for organic floating
    const pitch = Math.sin(i * 0.9) * 0.03;

    const url = `assets/photos-brain/photo-${i + 1}.jpg`;
    const tex = new THREE.TextureLoader().load(
      url,
      (t2) => {
        t2.colorSpace = THREE.SRGBColorSpace;
        t2.minFilter = THREE.LinearFilter;
        t2.magFilter = THREE.LinearFilter;
      },
      undefined, undefined
    );
    disposables.push(tex);

    const plane = new THREE.Mesh(slicePlaneGeo, makeSliceMaterial(tex));
    plane.position.set(x, Y_CENTER, z);
    plane.rotation.set(pitch, yaw, 0);

    const frame = makeFrameLines();
    frame.position.copy(plane.position);
    frame.rotation.copy(plane.rotation);

    sliceGroup.add(plane, frame);
    slices.push({ plane, frame, t, baseZ: z });
  }
  scene.add(sliceGroup);

  /* ============================================================
     NEURAL PARTICLES + CONNECTION LINES (teal)
  ============================================================ */
  const NEURAL_COUNT = 380;
  const neuralPositions = new Float32Array(NEURAL_COUNT * 3);
  for (let i = 0; i < NEURAL_COUNT; i++) {
    const theta = Math.random() * Math.PI * 2;
    const phi   = Math.acos(2 * Math.random() - 1);
    const r     = 3.8 + Math.random() * 3.0;
    neuralPositions[i * 3]     = r * Math.sin(phi) * Math.cos(theta);
    neuralPositions[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta) * 0.85;
    neuralPositions[i * 3 + 2] = r * Math.cos(phi);
  }
  const neuralGeo = new THREE.BufferGeometry();
  neuralGeo.setAttribute('position', new THREE.BufferAttribute(neuralPositions, 3));
  const neuralMat = new THREE.PointsMaterial({
    color: 0x2a9d8f, size: 0.045, sizeAttenuation: true,
    transparent: true, opacity: 0.85, blending: THREE.AdditiveBlending, depthWrite: false,
  });
  const neuralParticles = new THREE.Points(neuralGeo, neuralMat);
  scene.add(neuralParticles);

  const CONNECTION_DIST = 0.75;
  const linePositions = [];
  for (let i = 0; i < NEURAL_COUNT; i++) {
    const i3 = i * 3;
    const ax = neuralPositions[i3], ay = neuralPositions[i3+1], az = neuralPositions[i3+2];
    for (let j = i + 1; j < Math.min(i + 10, NEURAL_COUNT); j++) {
      const j3 = j * 3;
      const dx = neuralPositions[j3] - ax, dy = neuralPositions[j3+1] - ay, dz = neuralPositions[j3+2] - az;
      if (dx*dx + dy*dy + dz*dz < CONNECTION_DIST * CONNECTION_DIST) {
        linePositions.push(ax, ay, az, ax + dx, ay + dy, az + dz);
      }
    }
  }
  const lineGeo = new THREE.BufferGeometry();
  lineGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(linePositions), 3));
  const lineMat = new THREE.LineBasicMaterial({
    color: 0x2a9d8f, transparent: true, opacity: 0.16,
    blending: THREE.AdditiveBlending, depthWrite: false,
  });
  const neuralLines = new THREE.LineSegments(lineGeo, lineMat);
  scene.add(neuralLines);

  /* ============================================================
     ANIMATION
  ============================================================ */
  const clock = new THREE.Clock();
  let raf = 0;

  function animate() {
    raf = requestAnimationFrame(animate);
    const t = clock.getElapsedTime();

    pointer.x += (pointer.tx - pointer.x) * 0.06;
    pointer.y += (pointer.ty - pointer.y) * 0.06;

    if (!prefersReduced) {
      // Brain shell idle rotation + pointer parallax
      brainShell.rotation.y = Math.sin(t * 0.12) * 0.06 + pointer.x * 0.25;
      brainShell.rotation.x = Math.cos(t * 0.09) * 0.04 + pointer.y * 0.15;

      // Slice stack: subtle Z-axis breathing + slight rotation
      sliceGroup.rotation.y = Math.sin(t * 0.08) * 0.04 - pointer.x * 0.18;
      sliceGroup.rotation.x = pointer.y * 0.08;
      sliceGroup.position.y = Math.sin(t * 0.4) * 0.04;

      neuralParticles.rotation.y = t * 0.04 + pointer.x * 0.1;
      neuralParticles.rotation.x = t * 0.02;
      neuralLines.rotation.copy(neuralParticles.rotation);
    }

    const scrollNorm = scrollY / window.innerHeight;
    camera.position.x = pointer.x * 0.4;
    camera.position.y = -pointer.y * 0.25 + scrollNorm * 1.2;
    camera.lookAt(0, 0, 0);

    renderer.render(scene, camera);
  }

  const observer = new IntersectionObserver((entries) => {
    entries.forEach(e => {
      if (e.isIntersecting) { if (!raf) animate(); }
      else { if (raf) { cancelAnimationFrame(raf); raf = 0; } }
    });
  }, { threshold: 0 });
  observer.observe(canvas);

  // VRAM cleanup on page unload (UI/UX Pro Max audit fix)
  window.addEventListener('beforeunload', () => {
    for (const d of disposables) {
      if (d && typeof d.dispose === 'function') d.dispose();
    }
    renderer.dispose();
  });
}