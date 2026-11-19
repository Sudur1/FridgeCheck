#!/usr/bin/env node
// Score the trained detector on real fridge photos it has never seen.
//   npm run eval            (uses eval/openimages-fridge, made by `npm run fetch-openimages`)
//
// Two scores:
//   • item-list score: per photo, is each item correctly in the "You have" list? (what parents see)
//   • box score: does a box with the right label land on the item (IoU > 0.3)?
// Note: Open Images does not box every item in a photo, so real precision is somewhat
// higher than reported (some "wrong" finds are real items nobody annotated).

import { readdir, readFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { join, dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { FridgeDetector, iou } from '../public/js/ml/detector.js';
import { BACKGROUND, normalizeItem, isDetectable } from '../public/js/ml/labels.js';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const DIR = join(ROOT, process.argv[2] || 'eval/openimages-real');
const MAX = 900; // same as the app

if (!existsSync(DIR)) {
  console.log(`No evaluation set at ${DIR}. Run: npm run fetch-openimages`);
  process.exit(0);
}
const sharp = (await import('sharp')).default;
const tree = JSON.parse(await readFile(join(ROOT, 'public/models/tree.json'), 'utf8'));
const settingsFile = join(ROOT, 'public/models/detector.json');
const settings = existsSync(settingsFile) ? JSON.parse(await readFile(settingsFile, 'utf8')) : {};
const det = new FridgeDetector(tree, { smoothing: settings.smoothing, minConfidence: settings.minConfidence });
const names = (await readFile(join(DIR, 'data.yaml'), 'utf8')).match(/names:\s*\[(.*)\]/)[1].split(',').map((s) => s.trim().replace(/'/g, ''));
const mapName = (n) => (n === BACKGROUND ? null : isDetectable(normalizeItem(n)) ? normalizeItem(n) : null);

let tp = 0, fp = 0, fn = 0, bTp = 0, bGt = 0;
const per = {};
const files = (await readdir(join(DIR, 'images'))).filter((f) => f.endsWith('.jpg'));
for (const f of files) {
  const { data, info } = await sharp(join(DIR, 'images', f)).resize(MAX, MAX, { fit: 'inside' }).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  const img = { width: info.width, height: info.height, data: new Uint8ClampedArray(data.buffer, data.byteOffset, data.length) };
  const rows = (await readFile(join(DIR, 'labels', f.replace('.jpg', '.txt')), 'utf8')).split('\n').filter((r) => r && !r.startsWith('#')).map((r) => r.split(' ').map(Number));
  const gts = rows.map(([c, cx, cy, w, h]) => ({ label: mapName(names[c]), box: { x: (cx - w / 2) * img.width, y: (cy - h / 2) * img.height, w: w * img.width, h: h * img.height } })).filter((g) => g.label);
  const { detections } = await det.detect(img);

  // item-list score
  const truth = new Set(gts.map((g) => g.label));
  const found = new Set(detections.map((d) => d.label));
  for (const l of found) { truth.has(l) ? tp++ : fp++; per[l] = per[l] || { tp: 0, fp: 0, fn: 0 }; truth.has(l) ? per[l].tp++ : per[l].fp++; }
  for (const l of truth) if (!found.has(l)) { fn++; per[l] = per[l] || { tp: 0, fp: 0, fn: 0 }; per[l].fn++; }
  // box score
  for (const g of gts) { bGt++; if (detections.some((d) => d.label === g.label && iou(d.box, g.box) > 0.3)) bTp++; }
}

const pct = (v) => `${(v * 100).toFixed(0)}%`;
console.log(`\n🧪 Real photos never used in training: ${files.length}\n`);
console.log(`  "You have" list  — correct items found (recall): ${pct(tp / (tp + fn || 1))}   items listed that are right (precision): ${pct(tp / (tp + fp || 1))}`);
console.log(`  Boxes            — items with a correct box: ${pct(bTp / (bGt || 1))} (${bTp}/${bGt})\n`);
console.log('  per item (found / missed / wrongly listed):');
for (const [k, v] of Object.entries(per).sort((a, b) => b[1].tp + b[1].fn - (a[1].tp + a[1].fn))) {
  console.log(`    ${k.padEnd(11)} ${String(v.tp).padStart(3)} / ${String(v.fn).padStart(3)} / ${String(v.fp).padStart(3)}`);
}
console.log('');
