#!/usr/bin/env node
// Tune the detector's decision settings on real photos, then report on photos that
// played no part in training OR tuning.
//   npm run tune
//
// With the Roboflow fridge sets (npm run make-eval):
//   tune on   eval/fridge-valid   (real fridge interiors, never trained on)
//   report on eval/fridge-test    (real fridge interiors, never trained on, never tuned on)
// Without them it falls back to splitting eval/openimages-real into halves A/B.
// Writes public/models/detector.json (read by the app) and eval/report.json (for the write-up).

import { readdir, readFile, writeFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { join, dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { FridgeDetector, iou } from '../public/js/ml/detector.js';
import { BACKGROUND, normalizeItem, isDetectable, DETECTABLE } from '../public/js/ml/labels.js';
import { mulberry32 } from '../public/js/ml/color.js';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const sharp = (await import('sharp')).default;
// MODEL=path/to/tree.json scores another model; OUT=dir writes its results there instead of the app
const MODEL = process.env.MODEL || join(ROOT, 'public/models/tree.json');
const OUT = process.env.OUT || null;
const det = new FridgeDetector(JSON.parse(await readFile(MODEL, 'utf8')));
const EXTRA = !process.env.NO_EXTRA; // NO_EXTRA=1 skips the close-up / Open Images side reports
const mapName = (n) => (n === BACKGROUND ? null : isDetectable(normalizeItem(n)) ? normalizeItem(n) : null);
const IDS = DETECTABLE.map((d) => d.id);
const MAX = Number(process.env.TUNE_MAX) || 400; // photos per set (keeps tuning to a few minutes)

async function loadCases(dir, label, halfOf = null, keep = () => true) {
  if (!existsSync(dir)) return [];
  const names = (await readFile(join(dir, 'data.yaml'), 'utf8')).match(/names:\s*\[(.*)\]/)[1].split(',').map((s) => s.trim().replace(/'/g, ''));
  const all = (await readdir(join(dir, 'images'))).filter((f) => f.endsWith('.jpg') && keep(f)).sort();
  const pick = mulberry32(3);
  const files = all.length > MAX ? [...all].sort(() => pick() - 0.5).slice(0, MAX).sort() : all;
  const cases = [];
  process.stdout.write(`🔍 ${label}: analysing ${files.length} photos (K-Means regions + features) ...`);
  for (const f of files) {
    const { data, info } = await sharp(join(dir, 'images', f)).resize(900, 900, { fit: 'inside' }).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
    const img = { width: info.width, height: info.height, data: new Uint8ClampedArray(data.buffer, data.byteOffset, data.length) };
    const rows = (await readFile(join(dir, 'labels', f.replace('.jpg', '.txt')), 'utf8')).split('\n').filter((r) => r.trim() && !r.startsWith('#')).map((r) => r.trim().split(/\s+/).map(Number));
    const gts = rows.map(([c, cx, cy, w, h]) => ({ label: mapName(names[c]), box: { x: (cx - w / 2) * img.width, y: (cy - h / 2) * img.height, w: w * img.width, h: h * img.height } })).filter((g) => g.label);
    // simulated family list: each item really in the photo is on it only 60% of the time
    // (so food NOT on the list is also in the photo), plus 5 random items that are not there
    const rand = mulberry32(all.indexOf(f) + 1);
    const present = [...new Set(gts.map((g) => g.label))];
    const onList = present.filter(() => rand() < 0.6);
    const others = IDS.filter((id) => !present.includes(id)).sort(() => rand() - 0.5).slice(0, 5);
    const half = halfOf ? ([...f].reduce((a, ch) => (a * 31 + ch.charCodeAt(0)) >>> 0, 7) % 2 ? 'A' : 'B') : null;
    cases.push({ f, img, gts, half, list: [...onList, ...others], analysis: await det.analyze(img) });
  }
  console.log(' done');
  return cases;
}

// Questions ("Is this in your fridge?") for list items the model ranks second.
// A wrong question costs the parent one tap; it does not put a wrong item under "You have".
// So they are scored separately: how many real list items they catch, and how many they miss.
function asks(subset) {
  let sureTp = 0, sureFp = 0, qTp = 0, qFp = 0, truthN = 0;
  for (const c of subset) {
    const dets = det.decide(c.analysis, c.img, { allowed: c.list });
    const list = new Set(c.list);
    const truth = new Set(c.gts.map((g) => g.label).filter((l) => list.has(l)));
    truthN += truth.size;
    const sureSet = new Set(dets.filter((d) => d.sure).map((d) => d.label));
    for (const l of sureSet) truth.has(l) ? sureTp++ : sureFp++;
    for (const d of dets.filter((d) => !d.sure && !sureSet.has(d.label))) truth.has(d.label) ? qTp++ : qFp++;
  }
  return {
    sureTp, sureFp, qTp, qFp, truthN,
    surePrecision: sureTp / (sureTp + sureFp || 1),
    foundShare: (sureTp + qTp) / (truthN || 1),
    questionsPerPhoto: (qTp + qFp) / (subset.length || 1),
    questionsRightShare: qTp / ((qTp + qFp) || 1),
  };
}

// listMode: the app only answers "which items on my list are here?"
function score(subset, listMode, per = null) {
  let tp = 0, fp = 0, fn = 0, boxHit = 0, boxN = 0;
  for (const c of subset) {
    const dets = det.decide(c.analysis, c.img, listMode ? { allowed: c.list } : {});
    const list = listMode ? new Set(c.list) : new Set(IDS);
    const truth = new Set(c.gts.map((g) => g.label).filter((l) => list.has(l)));
    const found = new Set(dets.map((d) => d.label).filter((l) => list.has(l)));
    const bump = (l, k) => { if (per) { per[l] ||= { tp: 0, fp: 0, fn: 0 }; per[l][k]++; } };
    for (const l of found) truth.has(l) ? (tp++, bump(l, 'tp')) : (fp++, bump(l, 'fp'));
    for (const l of truth) if (!found.has(l)) { fn++; bump(l, 'fn'); }
    for (const g of c.gts.filter((g) => list.has(g.label))) { boxN++; if (dets.some((d) => d.label === g.label && iou(d.box, g.box) > 0.3)) boxHit++; }
  }
  const precision = tp / (tp + fp || 1), recall = tp / (tp + fn || 1);
  const f1 = (2 * precision * recall) / (precision + recall || 1);
  return { precision, recall, f1, boxes: boxHit / (boxN || 1), wrongPerPhoto: fp / (subset.length || 1), photos: subset.length, tp, fp, fn };
}

det.tta = true; // compute both crops once; the grid below decides whether voting helps
// "What's in your fridge" is mostly single-item web photos; the other sets are real fridge interiors
const closeUp = (f) => f.startsWith('whatsinyourfridge_');
const fridgeValid = await loadCases(join(ROOT, 'eval', 'fridge-valid'), 'fridge-valid (fridge interiors)', null, (f) => !closeUp(f));
const fridgeTest = await loadCases(join(ROOT, 'eval', 'fridge-test'), 'fridge-test (fridge interiors)', null, (f) => !closeUp(f));
const closeTest = !EXTRA ? [] : await loadCases(join(ROOT, 'eval', 'fridge-test'), 'fridge-test (close-ups)', null, closeUp);
const oi = !EXTRA ? [] : await loadCases(join(ROOT, 'eval', 'openimages-real'), 'openimages-real', true);
const oiA = oi.filter((c) => c.half === 'A'), oiB = oi.filter((c) => c.half === 'B');
const FRIDGE = fridgeValid.length > 20 && fridgeTest.length > 20;
const A = FRIDGE ? fridgeValid : oiA;
const B = FRIDGE ? fridgeTest : oiB;
const nameA = FRIDGE ? 'fridge-valid, fridge interiors' : 'Open Images half A', nameB = FRIDGE ? 'fridge-test, fridge interiors' : 'Open Images half B';
const pct = (v) => `${(v * 100).toFixed(0)}%`;

let best = null;
console.log(`\n  tuning on ${nameA} (${A.length} photos), list mode, F1 score`);
// list mode: how far a list item may be below the forest's top answer and still be asked about.
// Choice: most list items found (sure + questions), keeping sure items at least 85% right and
// at most 2 questions per photo.
for (const tta of [false]) {
  for (const smoothing of [0.05, 0.5]) {
    for (const listRescue of [0, 0.1, 0.15, 0.2, 0.3]) {
      for (const minConfidence of [0.12, 0.16, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]) {
        det.tta = tta; det.smoothing = smoothing; det.minConfidence = minConfidence; det.listRescue = listRescue;
        const a = asks(A);
        const ok = a.surePrecision >= 0.85 && a.questionsPerPhoto <= 2;
        if (!ok) continue;
        const s = score(A, true);
        if (!best || a.foundShare > best.foundShare) best = { tta, smoothing, minConfidence, listRescue, s, foundShare: a.foundShare };
      }
    }
  }
}
if (!best) { det.listRescue = 0; best = { tta: false, smoothing: 0.05, minConfidence: 0.25, listRescue: 0, s: score(A, true), foundShare: 0 }; }
det.tta = best.tta; det.smoothing = best.smoothing; det.minConfidence = best.minConfidence; det.listRescue = best.listRescue;
console.log(`  best: smoothing ${best.smoothing}, cut-off ${best.minConfidence}, list rescue ${best.listRescue}, two-crop voting ${best.tta ? 'on' : 'off'} (F1 ${best.s.f1.toFixed(3)})`);

// "sure" cut-off: above it an item goes straight into "You have"; between the two
// cut-offs the app asks the parent instead. The most precise cut-off that still finds
// at least 20% of items on the tuning set.
let sure = null;
for (const c of [0.14, 0.16, 0.18, 0.2, 0.22, 0.25, 0.28, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6]) {
  if (c <= best.minConfidence) continue;
  det.minConfidence = c;
  const s = score(A, true);
  if (s.recall >= 0.2 && (!sure || s.precision > sure.s.precision)) sure = { c, s };
}
sure ||= { c: best.minConfidence };
det.minConfidence = sure.c;
const sureB = score(B, true);
const sureOi = oiB.length ? score(oiB, true) : null;
const sureClose = closeTest.length ? score(closeTest, true) : null;
det.minConfidence = best.minConfidence;

const perItem = {};
const free = score(B, false), list = score(B, true, perItem);
const askB = asks(B);
const oiList = oiB.length ? score(oiB, true) : null;
const closeList = closeTest.length ? score(closeTest, true) : null;

console.log(`\n📊 Report on ${nameB} (${B.length} photos: never trained on, never tuned on)`);
console.log('                                 all items    list mode    "sure" only');
const row = (name, k, fmt) => console.log(`  ${name.padEnd(30)}${fmt(free[k]).padStart(9)}${fmt(list[k]).padStart(13)}${fmt(sureB[k]).padStart(14)}`);
row('items reported that are right', 'precision', pct);
row('real items found', 'recall', pct);
row('F1', 'f1', (v) => v.toFixed(2));
row('wrong items per photo', 'wrongPerPhoto', (v) => v.toFixed(2));
row('items with a correct box', 'boxes', pct);
console.log(`\n  Questions ("Is this in your fridge?"), list mode, fridge-test: ${askB.questionsPerPhoto.toFixed(2)} per photo; ${pct(askB.questionsRightShare)} of questions right; ${pct(askB.foundShare)} of list items found (sure + asked); sure items ${pct(askB.surePrecision)} right`);
if (oiList) console.log(`\n  Open Images close-ups (half B, ${oiB.length} photos), list mode: ${pct(oiList.precision)} right, ${pct(oiList.recall)} found, ${oiList.wrongPerPhoto.toFixed(2)} wrong/photo; "sure" ${pct(sureOi.precision)} right`);
if (closeList) console.log(`  Close-up test photos (${closeTest.length}), list mode: ${pct(closeList.precision)} right, ${pct(closeList.recall)} found, ${closeList.wrongPerPhoto.toFixed(2)} wrong/photo; "sure" ${pct(sureClose.precision)} right`);
console.log('\n  per item on the test set (found / missed / wrongly reported):');
for (const [k, v] of Object.entries(perItem).sort((a, b) => b[1].tp + b[1].fn - (a[1].tp + a[1].fn))) console.log(`    ${k.padEnd(11)} ${String(v.tp).padStart(4)} / ${String(v.fn).padStart(4)} / ${String(v.fp).padStart(4)}`);

const round = (s) => s && Object.fromEntries(Object.entries(s).map(([k, v]) => [k, typeof v === 'number' ? +v.toFixed(3) : v]));
if (OUT) await (await import('node:fs/promises')).mkdir(OUT, { recursive: true });
await writeFile(OUT ? join(OUT, 'detector.json') : join(ROOT, 'public/models/detector.json'), JSON.stringify({
  smoothing: best.smoothing,
  minConfidence: best.minConfidence,
  listRescue: best.listRescue,
  sureConfidence: sure.c,
  tta: best.tta,
  tunedOn: `${nameA} (${A.length} photos)`,
  reportedOn: `${nameB} (${B.length} photos)`,
  report: { listMode: round(list), allItems: round(free), sureOnly: round(sureB), questions: round(askB) },
}, null, 2));
await writeFile(OUT ? join(OUT, 'report.json') : join(ROOT, 'eval', 'report.json'), JSON.stringify({
  model: MODEL,
  createdAt: new Date().toISOString(),
  settings: { smoothing: best.smoothing, minConfidence: best.minConfidence, listRescue: best.listRescue, sureConfidence: sure.c, tta: best.tta },
  tuning: { set: nameA, photos: A.length },
  test: { set: nameB, photos: B.length, allItems: round(free), listMode: round(list), sureOnly: round(sureB), questions: round(askB), perItem },
  closeUps: closeList ? { photos: closeTest.length, listMode: round(closeList), sureOnly: round(sureClose) } : null,
  openImages: oiList ? { photos: oiB.length, listMode: round(oiList), sureOnly: round(sureOi) } : null,
}, null, 2));
console.log('\n✅ Saved public/models/detector.json and eval/report.json\n');
