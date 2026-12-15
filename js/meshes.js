// The meshes of both 3D views: meshopt-compressed GLBs (data/<name>.glb), fetched once each and kept.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';

const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder), cache = new Map();

async function fetchBytes(name) {
  for (let k = 0; ; k++) {
    try { const r = await fetch(`data/${name}.glb`); if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`); return await r.arrayBuffer(); }
    catch (e) { if (k) throw e; await new Promise(res => setTimeout(res, 800)); }   // one retry
  }
}
export function loadGeom(name) {
  if (cache.has(name)) return cache.get(name);
  const p = fetchBytes(name).then(b => loader.parseAsync(b, '')).then(g => {
    let m = null; g.scene.updateMatrixWorld(true); g.scene.traverse(o => { if (o.isMesh && !m) m = o; });
    return prepGeom(m);
  });
  cache.set(name, p); p.catch(() => cache.delete(name));   // a failed mesh can be asked for again
  return p;
}
// quantized positions -> floats in the mesh's own frame; sRGB colour bytes -> linear floats
function prepGeom(mesh) {
  const src = mesh.geometry, g = new THREE.BufferGeometry(), q = src.getAttribute('position'), v = new THREE.Vector3(), pos = new Float32Array(q.count * 3);
  for (let i = 0; i < q.count; i++) v.fromBufferAttribute(q, i).applyMatrix4(mesh.matrixWorld).toArray(pos, 3 * i);
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setIndex(src.getIndex());
  const col = src.getAttribute('color');
  if (col) {
    const a = new Float32Array(col.count * 3), c = new THREE.Color(); let L = 0;
    for (let i = 0; i < col.count; i++) { c.setRGB(col.getX(i), col.getY(i), col.getZ(i), THREE.SRGBColorSpace).toArray(a, 3 * i); L += 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b; }
    g.setAttribute('color', new THREE.BufferAttribute(a, 3)); g.userData.lum = L / col.count;
  }
  g.computeVertexNormals(); g.computeBoundingSphere(); return g;
}
