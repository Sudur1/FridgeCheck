#!/usr/bin/env node
// Build the real-fridge evaluation sets from the downloaded Roboflow datasets.
//   npm run make-eval
//
//   eval/fridge-valid  <- every dataset's valid/ split   (used ONLY to tune thresholds)
//   eval/fridge-test   <- every dataset's test/ split    (never used for any decision:
//                                                         the final number for the thesis)
//
// Several Roboflow projects re-upload the same photos, so a photo can sit in the train
// split of one project and the test split of another. Every candidate eval photo is
// compared with every training photo using a perceptual "difference hash"; near-duplicates
// (Hamming distance <= 6 of 64 bits) are dropped so the test score is honest.

import { readdir, readFile, writeFile, mkdir, rm } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { join, dirname, resolve, basename, extname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { normalizeItem, isDetectable, DETECTABLE } from '../public/js/ml/labels.js';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const DATASETS = join(ROOT, 'datasets');
const sharp = (await import('sharp')).default;
const IMG = new Set(['.jpg', '.jpeg', '.png', '.webp']);
const NAMES = DETECTABLE.map((d) => d.id);

async function dhash(file) {
  const { data } = await sharp(file).greyscale().resize(9, 8, { fit: 'fill' }).raw().toBuffer({ resolveWithObject: true });
  let h = 0n;
  for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) h = (h << 1n) | (data[y * 9 + x] > data[y * 9 + x + 1] ? 1n : 0n);
  return h;
}
// polygon rows (class x1 y1 x2 y2 ...) -> bounding box
const polyToBox = (r) => {
  if (r.length === 5) return r;
  if (r.length < 7 || r.length % 2 === 0) return null;
  const xs = r.slice(1).filter((_, i) => i % 2 === 0), ys = r.slice(1).filter((_, i) => i % 2 === 1);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  return [r[0], (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0];
};
const ham = (a, b) => { let v = a ^ b, c = 0; while (v) { c += Number(v & 1n); v >>= 1n; } return c; };
const parseNames = (yaml) => {
  const inline = yaml.match(/names:\s*\[(.*)\]/);
  if (inline) return inline[1].split(',').map((s) => s.trim().replace(/^['"]|['"]$/g, ''));
  return yaml.split('names:')[1].split('\n').map((l) => l.match(/^\s*(?:-|\d+:)\s*(.+)$/)?.[1]?.trim().replace(/^['"]|['"]$/g, '')).filter(Boolean);
};

const sets = existsSync(DATASETS) ? (await readdir(DATASETS)).filter((d) => d.startsWith('roboflow-')) : [];
if (!sets.length) { console.log('No roboflow-* datasets. Run: ROBOFLOW_API_KEY=... npm run fetch-data -- --roboflow'); process.exit(1); }

console.log('\n🔎 Hashing training photos (to keep near-duplicates out of the test sets) ...');
const trainHashes = [];
const cands = { valid: [], test: [] };
for (const set of sets) {
  const names = parseNames(await readFile(join(DATASETS, set, 'data.yaml'), 'utf8'));
  const map = names.map((n) => { const id = normalizeItem(String(n).replace(/[-_]/g, ' ')); return isDetectable(id) ? NAMES.indexOf(id) : -1; });
  for (const split of ['train', 'valid', 'test']) {
    const dir = join(DATASETS, set, split, 'images');
    if (!existsSync(dir)) continue;
    for (const f of (await readdir(dir)).filter((x) => IMG.has(extname(x).toLowerCase()))) {
      const file = join(dir, f);
      const h = await dhash(file);
      if (split === 'train') { trainHashes.push(h); continue; }
      cands[split].push({ set, file, h, map, label: join(DATASETS, set, split, 'labels', f.replace(/\.[^.]+$/, '.txt')) });
    }
  }
  console.log(`   ${set}`);
}

const kept = [];
for (const split of ['valid', 'test']) {
  const out = join(ROOT, 'eval', `fridge-${split}`);
  await rm(out, { recursive: true, force: true });
  await mkdir(join(out, 'images'), { recursive: true });
  await mkdir(join(out, 'labels'), { recursive: true });
  let n = 0, dup = 0, boxes = 0;
  const perSet = {};
  for (const c of cands[split]) {
    if (trainHashes.some((t) => ham(t, c.h) <= 6) || kept.some((k) => ham(k, c.h) <= 6)) { dup++; continue; }
    if (!existsSync(c.label)) continue;
    const rows = (await readFile(c.label, 'utf8')).split('\n').map((r) => r.trim().split(/\s+/).map(Number)).map(polyToBox).filter(Boolean);
    const mapped = rows.filter((r) => c.map[r[0]] >= 0).map((r) => [c.map[r[0]], ...r.slice(1)]);
    kept.push(c.h);
    const name = `${c.set.replace('roboflow-', '')}_${basename(c.file).slice(0, 40).replace(/[^\w.-]/g, '')}_${n}`;
    await sharp(c.file).rotate().resize(900, 900, { fit: 'inside', withoutEnlargement: true }).jpeg({ quality: 90 }).toFile(join(out, 'images', `${name}.jpg`));
    await writeFile(join(out, 'labels', `${name}.txt`), mapped.map((r) => r.join(' ')).join('\n'));
    n++; boxes += mapped.length;
    perSet[c.set] = (perSet[c.set] || 0) + 1;
  }
  await writeFile(join(out, 'data.yaml'), `# FridgeCheck ${split} set built by scripts/make-eval.js from Roboflow ${split}/ splits\nnc: ${NAMES.length}\nnames: [${NAMES.map((x) => `'${x}'`).join(', ')}]\n`);
  console.log(`\n✅ eval/fridge-${split}: ${n} photos, ${boxes} labelled items (${dup} near-duplicates of training photos removed)`);
  for (const [k, v] of Object.entries(perSet)) console.log(`     ${k}: ${v}`);
}
