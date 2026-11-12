import { NodeIO } from '@gltf-transform/core'; import { ALL_EXTENSIONS } from '@gltf-transform/extensions'; import { MeshoptDecoder } from 'meshoptimizer'; import { getBounds } from '@gltf-transform/functions';
await MeshoptDecoder.ready; const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({ 'meshopt.decoder': MeshoptDecoder });
const doc = await io.read(process.argv[2]); const rows = [];
for (const n of doc.getRoot().listNodes()) { const m = n.getMesh(); if (!m) continue; for (const p of m.listPrimitives()) { const t = (p.getIndices() ? p.getIndices().getCount() : p.getAttribute('POSITION').getCount()) / 3; const b = getBounds(n);
  rows.push([t, p.getMaterial()?.getName(), p.listSemantics().join('+'), b.min.map(v => v.toFixed(2)).join(','), b.max.map(v => v.toFixed(2)).join(',')]); } }
rows.sort((a, b) => b[0] - a[0]); for (const r of rows.slice(0, 15)) console.log(String(r[0]).padStart(8), (r[1] || '').slice(0, 30).padEnd(30), r[2].padEnd(22), r[3], '->', r[4]);
