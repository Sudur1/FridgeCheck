#!/usr/bin/env node
// How much do a parent's corrections help on later photos of the SAME fridge?
//   npm run eval-personal
//
// Uses the held-out fridge photos (eval/fridge-valid + eval/fridge-test, never trained on).
// Each source dataset was shot in one fridge, so it stands in for "one family".
// For each family, photos are put in a fixed random order. A simulated parent goes through
// the first K photos and answers like in the app:
//   • each item the app reports (sure or question): Yes if it is really there, otherwise No
//   • each list item the app missed: "We missed something" + tap on the middle of the item
// The remaining photos of that family are then scored with and without the taught examples.
// The forest itself is never retrained, and no photo is both taught and scored.

import { readdir, readFile, writeFile, mkdir } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { join, dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { FridgeDetector } from '../public/js/ml/detector.js';
import { BACKGROUND, normalizeItem, isDetectable, DETECTABLE } from '../public/js/ml/labels.js';
import { mulberry32 } from '../public/js/ml/color.js';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const sharp = (await import('sharp')).default;
const tree = JSON.parse(await readFile(join(ROOT, 'public/models/tree.json'), 'utf8'));
const settings = JSON.parse(await readFile(join(ROOT, 'public/models/detector.json'), 'utf8'));
const det = new FridgeDetector(tree, settings);
if (process.env.RADIUS) det.personalRadius = Number(process.env.RADIUS);
const IDS = DETECTABLE.map((d) => d.id);
const FAMILIES = ['aicook', 'fridge-objects', 'smartecofridge'];
const KS = [1, 3, 5, 10];
const MAX_SCORED = Number(process.env.MAX_SCORED) || 40; // scored photos per family

async function loadSet(split) {
  const dir = join(ROOT, 'eval', split);
  if (!existsSync(dir)) return [];
  const names = (await readFile(join(dir, 'data.yaml'), 'utf8')).match(/names:\s*\[(.*)\]/)[1].split(',').map((s) => s.trim().replace(/'/g, ''));
  const out = [];
  for (const f of (await readdir(join(dir, 'images'))).filter((x) => x.endsWith('.jpg'))) {
    const fam = FAMILIES.find((p) => f.startsWith(`${p}_`));
    if (fam) out.push({ fam, file: join(dir, 'images', f), label: join(dir, 'labels', f.replace('.jpg', '.txt')), names });
  }
  return out;
}

async function prepare(c, seed) {
  const { data, info } = await sharp(c.file).resize(900, 900, { fit: 'inside' }).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  const img = { width: info.width, height: info.height, data: new Uint8ClampedArray(data.buffer, data.byteOffset, data.length) };
  const rows = (await readFile(c.label, 'utf8')).split('\n').filter((r) => r.trim()).map((r) => r.trim().split(/\s+/).map(Number));
  const map = (n) => (n === BACKGROUND ? null : isDetectable(normalizeItem(n)) ? normalizeItem(n) : null);
  const gts = rows.map(([k, cx, cy, w, h]) => ({ label: map(c.names[k]), box: { x: (cx - w / 2) * img.width, y: (cy - h / 2) * img.height, w: w * img.width, h: h * img.height } })).filter((g) => g.label);
  const rand = mulberry32(seed);
  const present = [...new Set(gts.map((g) => g.label))];
  const list = [...present.filter(() => rand() < 0.6), ...IDS.filter((id) => !present.includes(id)).sort(() => rand() - 0.5).slice(0, 5)];
  return { ...c, img, gts, list, analysis: await det.analyze(img) };
}

/** What the parent would teach on one photo. */
function answers(c) {
  const dets = det.decide(c.analysis, c.img, { allowed: c.list });
  const truth = new Set(c.gts.map((g) => g.label));
  const ex = [];
  for (const d of dets) ex.push({ x: c.analysis.feats[d.idx], label: truth.has(d.label) ? d.label : BACKGROUND });
  const found = new Set(dets.filter((d) => truth.has(d.label)).map((d) => d.label));
  const s = c.analysis.scale;
  for (const g of c.gts) {
    if (!c.list.includes(g.label) || found.has(g.label)) continue;
    // tap on the middle of the missed item -> smallest region containing that point
    const x = (g.box.x + g.box.w / 2) * s, y = (g.box.y + g.box.h / 2) * s;
    let best = -1;
    c.analysis.boxes.forEach((b, i) => {
      if (x < b.x || x > b.x + b.w || y < b.y || y > b.y + b.h) return;
      if (best < 0 || b.w * b.h < c.analysis.boxes[best].w * c.analysis.boxes[best].h) best = i;
    });
    if (best >= 0) { ex.push({ x: c.analysis.feats[best], label: g.label }); found.add(g.label); }
  }
  return ex;
}

function score(cases) {
  let tp = 0, fp = 0, fn = 0, sTp = 0, sFp = 0, qTp = 0, qFp = 0;
  for (const c of cases) {
    const dets = det.decide(c.analysis, c.img, { allowed: c.list });
    const list = new Set(c.list);
    const truth = new Set(c.gts.map((g) => g.label).filter((l) => list.has(l)));
    const found = new Set(dets.map((d) => d.label));
    const sure = new Set(dets.filter((d) => d.sure).map((d) => d.label));
    for (const l of found) truth.has(l) ? tp++ : fp++;
    for (const l of truth) if (!found.has(l)) fn++;
    for (const l of sure) truth.has(l) ? sTp++ : sFp++;
    for (const l of found) if (!sure.has(l)) truth.has(l) ? qTp++ : qFp++;
  }
  const n = cases.length || 1;
  return {
    photos: cases.length,
    precision: +(tp / (tp + fp || 1)).toFixed(3),
    recall: +(tp / (tp + fn || 1)).toFixed(3),
    f1: +((2 * tp) / (2 * tp + fp + fn || 1)).toFixed(3),
    wrongPerPhoto: +(fp / n).toFixed(2),
    sureFoundShare: +(sTp / (tp + fn || 1)).toFixed(3),
    surePrecision: +(sTp / (sTp + sFp || 1)).toFixed(3),
    questionsPerPhoto: +((qTp + qFp) / n).toFixed(2),
  };
}

const all = [...(await loadSet('fridge-valid')), ...(await loadSet('fridge-test'))];
const results = {};
const pct = (v) => `${(v * 100).toFixed(0)}%`;
for (const fam of FAMILIES) {
  const order = mulberry32(42);
  const photos = all.filter((c) => c.fam === fam).sort((a, b) => (a.file < b.file ? -1 : 1)).sort(() => order() - 0.5);
  const need = Math.min(photos.length, Math.max(...KS) + MAX_SCORED);
  if (photos.length < Math.max(...KS) + 5) { console.log(`${fam}: only ${photos.length} photos, skipped`); continue; }
  process.stdout.write(`🔍 ${fam}: analysing ${need} photos ...`);
  const cases = [];
  for (let i = 0; i < need; i++) cases.push(await prepare(photos[i], i + 1));
  console.log(' done');
  // the same scored photos for every K: the ones after the largest teaching set
  const scored = cases.slice(Math.max(...KS));
  det.setPersonal([]);
  const before = score(scored);
  results[fam] = { scoredPhotos: scored.length, before, after: {} };
  console.log(`  ${fam}, ${scored.length} later photos, list mode`);
  console.log('  taught photos   answers   right   found   F1     wrong/photo   sure found   sure right   questions/photo');
  const line = (k, nEx, s) => console.log(`  ${String(k).padStart(6)}   ${String(nEx).padStart(10)}   ${pct(s.precision).padStart(5)}   ${pct(s.recall).padStart(5)}   ${s.f1.toFixed(2)}   ${s.wrongPerPhoto.toFixed(2).padStart(10)}   ${pct(s.sureFoundShare).padStart(10)}   ${pct(s.surePrecision).padStart(10)}   ${s.questionsPerPhoto.toFixed(2).padStart(14)}`);
  line(0, 0, before);
  for (const k of KS) {
    // teach in order, like a parent using the app photo after photo
    const ex = [];
    for (const c of cases.slice(0, k)) { det.setPersonal(ex); ex.push(...answers(c)); }
    det.setPersonal(ex);
    const s = score(scored);
    results[fam].after[k] = { answers: ex.length, ...s };
    line(k, ex.length, s);
  }
  det.setPersonal([]);
}

await mkdir(join(ROOT, 'eval', 'experiments', '5-personal-learning'), { recursive: true });
await writeFile(join(ROOT, 'eval', 'experiments', '5-personal-learning', `personal${process.env.RADIUS ? '-r' + process.env.RADIUS : ''}.json`), JSON.stringify({ createdAt: new Date().toISOString(), settings, families: results }, null, 2));
console.log('\n✅ Saved eval/experiments/5-personal-learning/personal.json\n');
