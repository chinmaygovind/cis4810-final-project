// Turn the baked REV11 (export/export.html) into a light real-time model.
// CAD parts are split along every hard edge, so meshopt can't simplify them as-is: drop normals, weld by position,
// cull parts too small to see from a chase camera, join by material, simplify hard, quantise. Normals are rebuilt in the
// viewer with a crease angle, which keeps the hard CAD edges crisp.
// cd viz && node tools/lighten.mjs assets/rev11_baked.glb assets/rev11_light.glb 0.12 0.04 0.006
//    and  WHEEL=1 node tools/lighten.mjs assets/rev11_baked.glb assets/rev11_wheel.glb 0.12 0.005 0.002
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS } from '@gltf-transform/extensions';
import { weld, simplify, join, flatten, dedup, prune, meshopt, getBounds } from '@gltf-transform/functions';
import { MeshoptEncoder, MeshoptDecoder, MeshoptSimplifier } from 'meshoptimizer';

const [inp, out, ratioArg, minArg] = process.argv.slice(2);
const ratio = +(ratioArg || 0.06), minSize = +(minArg || 0.03);
await Promise.all([MeshoptEncoder.ready, MeshoptDecoder.ready, MeshoptSimplifier.ready]);
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({ 'meshopt.encoder': MeshoptEncoder, 'meshopt.decoder': MeshoptDecoder });
const doc = await io.read(inp);
const tris = () => { let t = 0, d = 0; for (const n of doc.getRoot().listNodes()) { const m = n.getMesh(); if (!m) continue; for (const p of m.listPrimitives()) { d++; t += (p.getIndices() ? p.getIndices().getCount() : p.getAttribute('POSITION').getCount()) / 3; } } return [t, d]; };
console.log('before', tris());

// 1. cull nodes whose world bounding box is smaller than minSize (bolts, clips, connectors, wiring): invisible while driving,
//    and whole assemblies hidden inside the bodywork (the accumulator and its cell substacks are 3.2M of the 7.8M triangles)
// the wheels come out as their own model so the viewer can spin and steer them: WHEEL=1 keeps only the first wheel, else they are dropped
const WHEEL = /^WheelAssy$/, ONE_WHEEL = !!process.env.WHEEL;
const HIDDEN = /^(Accumulator Top for Top Assy|REV11 Substacks|WheelAssy)$|REV11 DAQDASH/;   // + the dash circuit board, sealed in its shell
const above = (n, re) => { for (let x = n; x; x = x.listParents().find(q => q.propertyType === 'Node')) if (re.test(x.getName())) return x; return null; };
const firstWheel = doc.getRoot().listNodes().find(n => WHEEL.test(n.getName()) && n.listChildren().length);   // (some WheelAssy nodes are empty)
const hiddenAbove = ONE_WHEEL ? n => above(n, WHEEL) !== firstWheel : n => !!above(n, HIDDEN);
let culled = 0;
for (const node of doc.getRoot().listNodes()) {
  if (!node.getMesh()) continue;
  const b = getBounds(node); const d = Math.hypot(b.max[0] - b.min[0], b.max[1] - b.min[1], b.max[2] - b.min[2]);
  if (!(d >= minSize) || hiddenAbove(node)) { node.setMesh(null); culled++; }
}
console.log('culled small parts', culled);
// 2. normals and tangents go; decal meshes keep their UVs
for (const mesh of doc.getRoot().listMeshes()) for (const p of mesh.listPrimitives()) { for (const s of ['NORMAL', 'TANGENT']) { const a = p.getAttribute(s); if (a) p.setAttribute(s, null); } }
await doc.transform(
  prune(), dedup(), flatten(), join({ keepNamed: false }),
  weld({ tolerance: 1e-4 }),
  simplify({ simplifier: MeshoptSimplifier, ratio, error: +(process.argv[6] || 0.02), lockBorder: false }),
  prune(),
  meshopt({ encoder: MeshoptEncoder, level: 'high' }),
);
// 3. textures: livery decals at 1024 px, CAD surface textures at 512 px; JPEG unless the image has transparency (PIL via python)
{ const { execFileSync } = await import('node:child_process');
  const resizer = `import sys, io\nfrom PIL import Image\nim = Image.open(io.BytesIO(sys.stdin.buffer.read())); m = int(sys.argv[1]); im.thumbnail((m, m))\nalpha = im.mode in ('RGBA', 'LA', 'P') and im.convert('RGBA').getextrema()[3][0] < 255\nout = io.BytesIO(); (im.convert('RGBA').save(out, 'PNG', optimize=True) if alpha else im.convert('RGB').save(out, 'JPEG', quality=86)); sys.stdout.buffer.write(out.getvalue())`;
  let before = 0, after = 0;
  for (const tex of doc.getRoot().listTextures()) {
    const decal = tex.listParents().some(p => p.propertyType === 'Material' && /decal/i.test(p.getName()));
    const img = tex.getImage(); before += img.byteLength;
    const outb = execFileSync('python3', ['-c', resizer, decal ? '1024' : '512'], { input: Buffer.from(img), maxBuffer: 1 << 28 });
    if (outb.length < img.byteLength) { tex.setImage(new Uint8Array(outb)); tex.setMimeType(outb[0] === 0x89 ? 'image/png' : 'image/jpeg'); }
    after += tex.getImage().byteLength; }
  console.log(`textures ${(before / 1e6).toFixed(1)} MB -> ${(after / 1e6).toFixed(1)} MB`); }
console.log('after', tris(), 'materials', doc.getRoot().listMaterials().length);
await io.write(out, doc);
