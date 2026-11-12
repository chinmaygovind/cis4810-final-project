import { NodeIO } from '@gltf-transform/core'; import { ALL_EXTENSIONS } from '@gltf-transform/extensions'; import { MeshoptDecoder } from 'meshoptimizer';
await MeshoptDecoder.ready; const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({ 'meshopt.decoder': MeshoptDecoder });
const doc = await io.read(process.argv[2]); let t = 0, p = 0, inst = 0;
for (const m of doc.getRoot().listMeshes()) { const k = m.listParents().filter(x => x.propertyType === 'Node').length; inst += k; for (const q of m.listPrimitives()) { p += k; t += k * (q.getIndices() ? q.getIndices().getCount() : q.getAttribute('POSITION').getCount()) / 3; } }
console.log('meshes', doc.getRoot().listMeshes().length, 'draws', p, 'tris', Math.round(t), 'materials', doc.getRoot().listMaterials().length, 'textures', doc.getRoot().listTextures().length);
