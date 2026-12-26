#!/usr/bin/env node
/// H-passivated Si nanocrystals from the generator of FireCore (web/molgui_webgpu/Nanocrystals.js): spheres, facets, Wulff shapes, rings of 5 and 7 (collapsed / inserted SiH2), dimers (fused), silyl groups.
/// Run: node gen_sih.mjs <out.json>     FIRECORE=<repository>.  Bulk defects are added by train_sih.py
import fs from 'node:fs'; import path from 'node:path'; import os from 'node:os';
const FC = process.env.FIRECORE || path.join(os.homedir(), 'git/FireCore'), RES = path.join(FC, 'cpp/common_resources');
const { loadMMParams, buildCrystalFromCIFText, getHeavyZ, generateNanocrystal, genArgsFromConfig, mulberry32 } = await import(path.join(FC, 'web/molgui_webgpu/Nanocrystals.js'));
const { stripHHBonds } = await import(path.join(FC, 'web/common_js/MolIO.js')); const { molToCrystalArrays } = await import(path.join(FC, 'web/common_js/npzIO.js'));
const S = [], sph = (R) => ({ cutMode: 'sphere', sphereR: R, sphereNrep: 4 }), wul = (s, n) => ({ cutMode: 'wulff', wulffShape: s, wulffNLat: n }), pla = (t, c) => ({ cutMode: 'planes', planeTemplates: t, planeCScale: c });
for (const R of [3.0, 3.8, 4.5, 5.0, 5.5, 6.0, 6.5, 7.5]) S.push([`sphere${R}`, sph(R), {}, 1]);
for (const s of ['cube', 'octahedron']) for (const k of [null, '5ring', '7ring']) S.push([`${s}${k ? '_' + k : ''}`, wul(s, 0.85), k ? { kind: k } : {}, 1]);
for (const t of [['a100'], ['a110'], ['a111'], ['a111', 'a100']]) for (const c of [0.2, 0.25, 0.3]) S.push([`planes_${t.join('_')}_${c}`, pla(t, c), {}, 1]);
for (const R of [3.8, 4.5, 5.0, 5.5, 6.5]) for (const seed of [1, 2]) { S.push([`sphere${R}_collapse${seed}`, sph(R), { collapseProb: 0.4 }, seed]); S.push([`sphere${R}_insert${seed}`, sph(R), { insertProb: 0.15 }, seed]); S.push([`sphere${R}_fuse${seed}`, sph(R), { fuseProb: 0.7 }, seed]); }
for (const R of [3.8, 4.5]) S.push([`sphere${R}_silyl`, sph(R), { silyl100Prob: 0.3, silylNHReplace: 1 }, 3]);
const log = console.log; console.log = () => { }; const out = [], bad = [];
for (const [name, cut, defects, seed] of S) try {
    const a = genArgsFromConfig({ cif: path.join(RES, 'crystals/Si-sym.cif'), applySymmetry: 1, cut, replication: { nx: 1, ny: 1, nz: 1 }, passivation: { caps: 'H', capHHBonds: 0, resolveClashes: 0, outwardBias: 0 }, defects }, RES, { seed, samples: 1, maxFiles: 1 }); Math.random = mulberry32(seed);
    const cell = buildCrystalFromCIFText(fs.readFileSync(a.cif, 'utf8'), a), r = generateNanocrystal(a, cell, loadMMParams(a), getHeavyZ(cell), 1), mol = r.mol; stripHHBonds(mol); mol.packHeaviesThenH(); const q = molToCrystalArrays(mol);
    out.push({ name, Z: Array.from(q.Z), pos: Array.from(q.pos), bonds: Array.from(q.bonds_ij), counts: [r.nCollapsed, r.nInserted, r.nFused, r.nSilyl] });
} catch (e) { bad.push(`${name}: ${String(e.message).slice(0, 110)}`); }
console.log = log; fs.writeFileSync(process.argv[2], JSON.stringify(out)); console.log(`${out.length} crystals, ${bad.length} refused\n` + bad.join('\n')); console.log(out.map(o => `${o.name} ${o.Z.length} [${o.counts}]`).join('; '));
