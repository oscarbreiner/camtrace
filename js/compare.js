// Examples: one row per photo, every method on the same meshes in turning views (#exGrid). Stored poses and ICP-Rot only.
import * as THREE from 'three';
import { loadGeom } from './meshes.js';

const $ = id => document.getElementById(id);
const cv2w = v => new THREE.Vector3(v.x, -v.y, -v.z);
const fmt = e => (e == null ? 'n/a' : `${e.toFixed(1)}°`);
const mean = a => { const b = a.filter(x => x != null); return b.length ? b.reduce((s, x) => s + x, 0) / b.length : null; };

function webglOK() { try { const c = document.createElement('canvas'); return !!(c.getContext('webgl2') || c.getContext('webgl')); } catch (_) { return false; } }

// ---------- meshes ----------
const liftUp = { value: new THREE.Vector3(0, 1, 0) };
function objMaterial(g) {
  const m = new THREE.MeshLambertMaterial({ vertexColors: !!g.getAttribute('color'), color: g.getAttribute('color') ? 0xffffff : 0xa9adb3 });
  if (g.userData.lum < 0.02) {   // near-black meshes: a sky and a rim term, as in the placement tool
    m.customProgramCacheKey = () => 'lift';
    m.onBeforeCompile = sh => {
      sh.uniforms.liftUp = liftUp;
      sh.fragmentShader = 'uniform vec3 liftUp;\n' + sh.fragmentShader.replace('#include <opaque_fragment>',
        `float rim = 1.0 - abs(normalize(normal).z);
        float sky = 0.5 + 0.5 * dot(normalize(normal), liftUp);
        outgoingLight += vec3(0.03) * sky + vec3(0.08) * rim * rim;
        #include <opaque_fragment>`);
    };
  }
  return m;
}
const mat4 = T => new THREE.Matrix4().set(...T.flat());

// ---------- shared scene pieces ----------
function baseScene() {
  const scene = new THREE.Scene(), root = new THREE.Group(); root.rotation.x = Math.PI; scene.add(root);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x8f8f8f, 2.0));
  const sun = new THREE.DirectionalLight(0xffffff, 1.3); sun.position.set(-2, 4, 3); scene.add(sun);
  return { scene, root };
}
async function placed(S, gen, m) {   // the generated meshes of one generator at the stored pose of one method
  const g = new THREE.Group(), objs = S.gens[gen].objs, geoms = await Promise.all(objs.map(o => loadGeom(o.file)));
  objs.forEach((o, k) => { if (!o.T[m]) return; const mesh = new THREE.Mesh(geoms[k], objMaterial(geoms[k])); mesh.matrixAutoUpdate = false; mesh.matrix.copy(mat4(o.T[m])); mesh.userData.k = k; g.add(mesh); });
  return g;
}
const upOf = S => (S.up_cv ? new THREE.Vector3(...S.up_cv).normalize() : new THREE.Vector3(0, -1, 0));
// ---------- examples: pick one photo, see every method on the same meshes in a 3 x 2 grid; the views turn together, drag to turn them ----------
const EXM = [['camtrace', 'CamTrace'], ['pose', 'SAM 3D Pose Output'], ['foundationpose', 'FoundationPose'], ['sam6d', 'SAM-6D'], ['gigapose', 'GigaPose'], ['megapose', 'MegaPose']];
const truthMat = new THREE.MeshBasicMaterial({ color: 0x9fe39f, transparent: true, opacity: 0.32, depthWrite: false, side: THREE.DoubleSide });
const edgeMat = new THREE.LineBasicMaterial({ color: 0x1f6b2a, transparent: true, opacity: 0.85 });
async function examples() {
  const host = $('exGrid'); if (!host) return;
  const EX = (await (await fetch('data/ex/examples.json')).json()).rows;   // the examples of the paper and the supplement, SAM 3D
  const gen = 'sam3d', still = matchMedia('(prefers-reduced-motion: reduce)').matches;
  // one picked example at a time: the photo and the picker on the left, the six methods in a 3 x 2 grid on the right
  host.innerHTML = `<div class="ex-side"><figure class="ex-c ph"><div class="ex-v"><img alt=""></div><figcaption><span>Photo</span><span class="v"></span></figcaption></figure>`
    + `<div class="ex-pick" role="tablist" aria-label="Examples">${EX.map((X, i) => `<button class="ex-b" role="tab" data-i="${i}" aria-selected="false" disabled title="Loading"><img src="${X.photo}" alt="" loading="lazy"><span class="nm">${X.name}</span><span class="ld"></span></button>`).join('')}</div></div>`
    + `<div class="ex-views">${EXM.map(([m, name]) => `<figure class="ex-c${m === 'camtrace' ? ' ours' : ''}"><div class="ex-v"><canvas data-m="${m}"></canvas><div class="ex-na" hidden>Not run on this example</div></div><figcaption><span>${name}</span><span class="v"></span></figcaption></figure>`).join('')}</div>`;
  const photo = host.querySelector('.ph img'), pinfo = host.querySelector('.ph .v'), btns = [...host.querySelectorAll('.ex-b')];
  const cells = [...host.querySelectorAll('.ex-views canvas')].map(cv => ({ cv, m: cv.dataset.m, ctx: cv.getContext('2d'), na: cv.nextElementSibling, v: cv.closest('figure').querySelector('.v') }));
  const rows = EX.map(X => ({ S: { ...X, gens: { sam3d: { methods: EXM.map(([m]) => m).filter(m => X.objs.every(o => o.T[m])), objs: X.objs } } }, ready: null, grabbed: false, az: 0, el: 0 }));
  // one offscreen renderer draws every view into the 2D canvas of its cell
  const R = new THREE.WebGLRenderer({ antialias: true, alpha: true }); R.setPixelRatio(1);
  let cur = null, on = false;
  async function build(r, onStep) {   // the meshes of one example, the truth, and a camera that orbits the true objects (else the CamTrace placement)
    const { S } = r, { scene, root } = baseScene(), up = upOf(S), files = [...S.gts, ...S.gens[gen].objs].map(o => o.file); let n = 0;
    await Promise.all(files.map(f => loadGeom(f).then(() => onStep(++n / files.length))));
    r.groups = {}; for (const m of S.gens[gen].methods) { r.groups[m] = await placed(S, gen, m); r.groups[m].visible = false; root.add(r.groups[m]); }
    const P = [];   // every true vertex (else the CamTrace placement): the view fits them tightly
    if (S.gts.length) {
      for (const t of S.gts) {
        const g = await loadGeom(t.file), mesh = new THREE.Mesh(g, truthMat), edge = new THREE.LineSegments(new THREE.EdgesGeometry(g, 40), edgeMat);
        mesh.renderOrder = 2; edge.renderOrder = 3; root.add(mesh, edge);
        const p = g.getAttribute('position'); for (let i = 0; i < p.count; i++) P.push(new THREE.Vector3().fromBufferAttribute(p, i));
      }
    } else for (const mesh of r.groups.camtrace.children) { const p = mesh.geometry.getAttribute('position'); for (let i = 0; i < p.count; i++) P.push(new THREE.Vector3().fromBufferAttribute(p, i).applyMatrix4(mesh.matrix)); }
    const fit = Q => { const c = new THREE.Box3().setFromPoints(Q).getCenter(new THREE.Vector3()); return [c, Q.reduce((a, p) => Math.max(a, p.distanceTo(c)), 0)]; };
    const [C, rad] = fit(P), zoom = k => 0.94 * k / Math.sin(THREE.MathUtils.degToRad(15));
    // orbit frame in three.js coordinates: up, and the direction from the objects back to the photo camera
    const U = cv2w(up), T = cv2w(C), back = T.clone().negate(); const F = back.clone().addScaledVector(U, -back.dot(U)).normalize();
    r.frame = { U, T, F, Rt: new THREE.Vector3().crossVectors(F, U), dist: zoom(rad) };
    // a placement that runs far out of the shared view gets its own view: it fits the truth and that placement together
    r.own = {};
    for (const m in r.groups) {
      const Q = P.slice();
      for (const mesh of r.groups[m].children) { const p = mesh.geometry.getAttribute('position'); for (let i = 0; i < p.count; i += 4) Q.push(new THREE.Vector3().fromBufferAttribute(p, i).applyMatrix4(mesh.matrix)); }
      const [c, k] = fit(Q);
      if (k > 1.3 * rad) r.own[m] = { T: cv2w(c), dist: zoom(k) * 1.1 };
    }
    r.el = Math.min(1.1, Math.max(-0.1, Math.asin(back.normalize().dot(U)) + 0.3));
    r.camera = new THREE.PerspectiveCamera(30, 1, 1, 10); scene.add(r.camera); r.camera.add(new THREE.DirectionalLight(0xffffff, 0.5));
    r.scene = scene; r.built = true;
  }
  function draw(r) {
    if (r !== cur || !r.built) return;
    const { U, F, Rt } = r.frame, d = F.clone().multiplyScalar(Math.cos(r.az)).addScaledVector(Rt, Math.sin(r.az)).multiplyScalar(Math.cos(r.el)).addScaledVector(U, Math.sin(r.el));
    for (const c of cells) {
      if (!r.groups[c.m]) continue;
      const { T, dist } = r.own[c.m] || r.frame;   // the shared view, or this cell's own
      r.camera.position.copy(T).addScaledVector(d, dist); r.camera.up.copy(U); r.camera.lookAt(T); r.camera.near = dist * 0.02; r.camera.far = dist * 10; r.camera.updateMatrixWorld();
      liftUp.value.copy(U).transformDirection(r.camera.matrixWorldInverse);
      const w = c.cv.clientWidth, h = c.cv.clientHeight; if (!w || !h) continue;
      const dpr = Math.min(devicePixelRatio, 2), W = Math.round(w * dpr), H = Math.round(h * dpr);
      if (c.cv.width !== W || c.cv.height !== H) { c.cv.width = W; c.cv.height = H; }
      if (R.domElement.width !== W || R.domElement.height !== H) R.setSize(W, H, false);
      r.camera.aspect = W / H; r.camera.updateProjectionMatrix();
      for (const m in r.groups) r.groups[m].visible = m === c.m;
      R.render(r.scene, r.camera); c.ctx.clearRect(0, 0, W, H); c.ctx.drawImage(R.domElement, 0, 0);
    }
  }
  function pick(i) {
    const r = rows[i], { S } = r, G = S.gens[gen], n = G.objs.length; cur = r;
    btns.forEach((b, j) => b.setAttribute('aria-selected', String(j === i)));
    photo.src = S.photo; photo.alt = `The photo: ${S.name}`; pinfo.textContent = `${S.bench} · ${n} object${n > 1 ? 's' : ''}`;
    for (const c of cells) {
      const has = G.methods.includes(c.m), e = has ? mean(G.objs.map(o => (o.rot || {})[c.m])) : null;
      c.cv.hidden = !has; c.na.hidden = has; c.v.textContent = e != null ? fmt(e) : '';
      c.cv.setAttribute('aria-label', `${S.name} placed by ${EXM.find(x => x[0] === c.m)[1]}`);
      if (has) c.ctx.clearRect(0, 0, c.cv.width, c.cv.height);
    }
    draw(r);
  }
  // a card of the list: closed while its example loads, open when it is here, and after an error a click tries again
  const step = (i, f) => { btns[i].querySelector('.ld').style.transform = `scaleX(${f.toFixed(2)})`; };
  function state(i, st) {
    const b = btns[i]; b.disabled = st === 'loading'; b.classList.toggle('err', st === 'error'); b.title = { loading: 'Loading', ready: '', error: 'Could not load. Click to try again.' }[st];
    if (st !== 'loading') step(i, 0);
  }
  function load(i) {   // -> true when the example can be drawn
    const r = rows[i]; if (r.ready) return r.ready;
    state(i, 'loading');
    return r.ready = build(r, f => step(i, f)).then(() => { state(i, 'ready'); return true; }, e => { console.error('example', r.S.key, e); r.ready = null; state(i, 'error'); return false; });
  }
  let want = 0;   // the example the reader asked for last
  btns.forEach((b, i) => b.addEventListener('click', async () => { want = i; if (await load(i) && want === i) { pick(i); b.scrollIntoView({ block: 'nearest', inline: 'nearest' }); } }));
  async function start() {   // the first example, then the others one by one
    pick(0);
    for (let i = 0; i < rows.length; i++) {
      if (i) await new Promise(res => (window.requestIdleCallback ? requestIdleCallback(res, { timeout: 150 }) : setTimeout(res, 60)));
      if (await load(i) && !cur.built && !rows[want].built) pick(want = i); else if (rows[i] === cur) draw(cur);
    }
  }
  for (const c of cells) {   // drag turns all six views and stops their own turning
    let last = null;
    c.cv.addEventListener('pointerdown', ev => { last = [ev.clientX, ev.clientY]; if (cur) cur.grabbed = true; c.cv.setPointerCapture(ev.pointerId); });
    c.cv.addEventListener('pointermove', ev => {
      if (!last || !cur || !cur.built) return;
      cur.az -= (ev.clientX - last[0]) * 0.01; cur.el = Math.min(1.45, Math.max(-0.6, cur.el + (ev.clientY - last[1]) * 0.01)); last = [ev.clientX, ev.clientY]; draw(cur);
    });
    const end = () => { last = null; }; c.cv.addEventListener('pointerup', end); c.cv.addEventListener('pointercancel', end);
  }
  // the meshes load once the section comes near the screen; the views turn while it is on screen
  new IntersectionObserver(es => { on = es[0].isIntersecting; }).observe(host);
  new IntersectionObserver((es, io) => { if (es[0].isIntersecting) { io.disconnect(); start(); } }, { rootMargin: '600px' }).observe(host);
  let t0 = performance.now();
  (function tick(now) {
    const dt = Math.min(0.1, (now - t0) / 1000); t0 = now;
    if (on && cur && cur.built && !cur.grabbed && !still) { cur.az += 0.3 * dt; draw(cur); }
    requestAnimationFrame(tick);
  })(t0);
  addEventListener('resize', () => cur && draw(cur));
}

(async function () {
  if (!document.getElementById('exGrid') || !webglOK()) return;
  examples().catch(e => console.error('examples', e));
})();
