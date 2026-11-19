#!/usr/bin/env node
// Write eval/REPORT.md: datasets, method, model comparison (ablation), per-item results
// and the confusion matrix, from the saved experiment results.
//   npm run report
//
// Experiments live in eval/experiments/<n>-<name>/ with
//   meta.json    { "title": "...", "description": "..." }
//   report.json  written by `OUT=eval/experiments/<dir> MODEL=... npm run tune`
//   metrics.json (optional) the training metrics of that model

import { readdir, readFile, writeFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { join, dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { getItem } from '../public/js/ml/labels.js';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const EXP = join(ROOT, 'eval', 'experiments');
const readJSON = async (f) => (existsSync(f) ? JSON.parse(await readFile(f, 'utf8')) : null);
const pct = (v) => (v == null ? '–' : `${(v * 100).toFixed(1)}%`);
const f2 = (v) => (v == null ? '–' : v.toFixed(3));

const exps = [];
for (const d of existsSync(EXP) ? (await readdir(EXP)).sort() : []) {
  const meta = await readJSON(join(EXP, d, 'meta.json'));
  const report = await readJSON(join(EXP, d, 'report.json'));
  if (meta && report) exps.push({ dir: d, meta, report, metrics: await readJSON(join(EXP, d, 'metrics.json')) });
}
if (!exps.length) { console.log('No experiments in eval/experiments yet.'); process.exit(0); }
const final = exps[exps.length - 1];
const metrics = final.metrics || (await readJSON(join(ROOT, 'public/models/metrics.json')));

// dataset sizes
const countDir = async (d) => (existsSync(d) ? (await readdir(d)).filter((f) => /\.(jpe?g|png|webp)$/i.test(f)).length : 0);
const sets = existsSync(join(ROOT, 'datasets')) ? (await readdir(join(ROOT, 'datasets'))).filter((d) => d.startsWith('roboflow-')) : [];
const dsRows = [];
for (const s of sets) {
  const yaml = await readFile(join(ROOT, 'datasets', s, 'data.yaml'), 'utf8');
  const lic = yaml.match(/license:\s*(.+)/)?.[1] || '?';
  const url = yaml.match(/url:\s*(.+)/)?.[1] || '';
  dsRows.push(`| ${s.replace('roboflow-', '')} | ${await countDir(join(ROOT, 'datasets', s, 'train', 'images'))} | ${await countDir(join(ROOT, 'datasets', s, 'valid', 'images'))} | ${await countDir(join(ROOT, 'datasets', s, 'test', 'images'))} | ${lic} | ${url} |`);
}
const evalCount = async (split) => {
  const files = existsSync(join(ROOT, 'eval', split, 'images')) ? await readdir(join(ROOT, 'eval', split, 'images')) : [];
  return { all: files.length, interiors: files.filter((f) => !f.startsWith('whatsinyourfridge_')).length };
};
const ev = { valid: await evalCount('fridge-valid'), test: await evalCount('fridge-test') };

const t = (r) => r.test;
const lines = [];
lines.push('# FridgeCheck — evaluation report', '');
lines.push(`_Generated ${new Date().toISOString().slice(0, 10)} by \`npm run report\`. All numbers come from photos that were never used for training; the test photos were also never used to choose any setting._`, '');

lines.push('## 1. Task', '');
lines.push('Given one photo of the inside of a fridge and a family\'s shopping list, decide for each list item whether it is in the fridge. Only classic machine learning is used: **K-Means** (segmentation, region proposals, dominant colours, egg blobs and the visual-word codebook), **Decision Trees** (CART, Gini; combined as a Random Forest) and **Apriori** (shopping suggestions). No neural networks and no external AI services.', '');

lines.push('## 2. Data', '');
lines.push('Real fridge photos with labelled boxes from Roboflow Universe (only each project\'s `train/` split is used for training):', '');
lines.push('| Dataset | train | valid | test | Licence | Source |', '|---|---|---|---|---|---|', ...dsRows, '');
lines.push(`Also used for training: Open Images V7 boxes (food classes + refrigerator photos), the Grocery Store Dataset (folder per product), copy-paste fridge scenes made from real item cut-outs, and procedural scenes.`, '');
lines.push(`**Evaluation sets** (\`npm run make-eval\`): \`eval/fridge-valid\` = all valid/ splits (${ev.valid.all} photos, ${ev.valid.interiors} fridge interiors), used only for tuning thresholds; \`eval/fridge-test\` = all test/ splits (${ev.test.all} photos, ${ev.test.interiors} fridge interiors), used only for the numbers below. Near-duplicate photos (perceptual difference hash, Hamming distance ≤ 6/64) of any training photo were removed. The main results use the fridge-interior photos; "What's in your fridge" is mostly single-item web photos and is reported separately.`, '');

lines.push('## 3. Method', '');
lines.push('1. **Region proposals** — the photo is resized to 320 px and segmented with K-Means on L\\*a\\*b\\* colour + position; regions are merged greedily (selective-search style, three strategies) and look-alike neighbours (eggs in a tray) are grouped.');
lines.push(`2. **Features** — ${metrics?.features || 295} numbers per region: 103 hand-crafted (colour statistics, hue histograms, K-Means dominant colours, Sobel/HOG edge directions, LBP texture, foreground shape, egg-blob count, carton score) + a **bag of visual words**: 49 local cell descriptors per region are assigned to ${metrics?.visualWords || 64} K-Means centroids, histogrammed over the whole region and its top and bottom halves.`);
lines.push('3. **Labels** — R-CNN style: proposals with IoU ≥ 0.55 to a labelled box take its label; proposals covering several items or none are "background"; untracked food (corn, onion...) is "background". **Hard-negative mining**: a first 12-tree forest scans 2,500 training fridge photos and every region it wrongly calls food is added as background.');
lines.push(`4. **Classifier** — Random Forest of ${metrics?.trees || 30} CART trees (Gini), class-balanced bootstrap, √features per split, max depth ${metrics?.depth || 26}.`);
lines.push('5. **Decision** — non-max suppression, door-strip and oversized-box filters; *list mode* (an item is reported only if the forest\'s top answer is on the family list); two thresholds tuned on fridge-valid: above the *sure* threshold an item is shown as "You have", between the two thresholds the parent is asked "Is this in your fridge?".', '');
lines.push('**Scoring.** Each test photo gets a simulated family list (every item really in the photo is on it with probability 0.6, plus 5 items that are not in the photo). For each list item: reported and present = true positive; reported but absent = false positive; present but not reported = false negative. Precision = TP/(TP+FP), recall = TP/(TP+FN).', '');

lines.push('## 4. Results — model comparison (fridge-test, fridge interiors, list mode)', '');
lines.push('| # | Model | Precision | Recall | F1 | Wrong items / photo | "Sure" precision | "Sure" recall | Region accuracy* |', '|---|---|---|---|---|---|---|---|---|');
exps.forEach((e, i) => {
  const r = t(e.report);
  lines.push(`| ${i + 1} | **${e.meta.title}** — ${e.meta.description} | ${pct(r.listMode.precision)} | ${pct(r.listMode.recall)} | ${f2(r.listMode.f1)} | ${r.listMode.wrongPerPhoto.toFixed(2)} | ${pct(r.sureOnly.precision)} | ${pct(r.sureOnly.recall)} | ${e.metrics?.realHeldOutAccuracy != null ? pct(e.metrics.realHeldOutAccuracy) : '–'} |`);
});
lines.push('', `Test set: ${t(final.report).photos} fridge-interior photos. \\*Region accuracy = share of real held-out region crops (split by photo) classified correctly among ${metrics?.classes?.length || 26} classes; not comparable across rows whose training data differ.`, '');
const fr = t(final.report);
lines.push('### Final model, all three operating points', '');
lines.push('| Mode | Precision | Recall | F1 | Wrong items / photo | Items with a correct box (IoU > 0.3) |', '|---|---|---|---|---|---|');
for (const [name, r] of [['All 25 items (no list)', fr.allItems], ['List mode', fr.listMode], ['List mode, "sure" items only', fr.sureOnly]]) lines.push(`| ${name} | ${pct(r.precision)} | ${pct(r.recall)} | ${f2(r.f1)} | ${r.wrongPerPhoto.toFixed(2)} | ${pct(r.boxes)} |`);
lines.push('', `Settings chosen on fridge-valid: smoothing ${final.report.settings.smoothing}, report threshold ${final.report.settings.minConfidence}, "sure" threshold ${final.report.settings.sureConfidence}, two-crop voting ${final.report.settings.tta ? 'on' : 'off'}.`, '');
if (final.report.closeUps) lines.push(`Close-up photos ("What's in your fridge" test split, ${final.report.closeUps.photos} photos), list mode: precision ${pct(final.report.closeUps.listMode.precision)}, recall ${pct(final.report.closeUps.listMode.recall)}.`, '');

lines.push('## 5. Results per item (final model, fridge-test, list mode)', '');
lines.push('| Item | In photos | Found | Missed | Wrongly reported | Precision | Recall |', '|---|---|---|---|---|---|---|');
for (const [k, v] of Object.entries(fr.perItem || {}).sort((a, b) => b[1].tp + b[1].fn - (a[1].tp + a[1].fn))) {
  lines.push(`| ${getItem(k).emoji} ${getItem(k).name} | ${v.tp + v.fn} | ${v.tp} | ${v.fn} | ${v.fp} | ${v.tp + v.fp ? pct(v.tp / (v.tp + v.fp)) : '–'} | ${v.tp + v.fn ? pct(v.tp / (v.tp + v.fn)) : '–'} |`);
}
lines.push('');

if (metrics?.realConfusion) {
  const conf = metrics.realConfusion;
  const cls = Object.keys(conf).sort((a, b) => Object.values(conf[b]).reduce((x, y) => x + y, 0) - Object.values(conf[a]).reduce((x, y) => x + y, 0));
  lines.push('## 6. Region classifier: confusion matrix', '');
  lines.push(`Real held-out region crops (${metrics.realHeldOutSamples} crops, split by photo), row = true class, column = predicted class, values in % of the row. Overall accuracy ${pct(metrics.realHeldOutAccuracy)}.`, '');
  const short = (c) => (c === 'background' ? 'bg' : c.slice(0, 5));
  lines.push(`| true \\ pred | ${cls.map(short).join(' | ')} |`, `|---|${cls.map(() => '---').join('|')}|`);
  for (const r of cls) {
    const n = Object.values(conf[r]).reduce((x, y) => x + y, 0);
    lines.push(`| **${r}** (${n}) | ${cls.map((c) => { const v = Math.round(((conf[r][c] || 0) / n) * 100); return c === r ? `**${v}**` : v ? String(v) : '·'; }).join(' | ')} |`);
  }
  lines.push('');
  lines.push('Per class (region level): ' + Object.entries(metrics.realPerClass || {}).map(([k, v]) => `${k} P ${pct(v.precision)} / R ${pct(v.recall)}`).join(' · '), '');
  if (metrics.topFeatures) lines.push('Most important features (mean Gini decrease): ' + metrics.topFeatures.map((f) => `${f.name} ${(f.importance * 100).toFixed(1)}%`).join(', '), '');
}

lines.push('## 7. Limitations', '');
lines.push('- Recall is limited by region proposals: an item the K-Means segmentation does not isolate as its own region cannot be found, however good the classifier is (egg trays and items hidden behind others suffer most).');
lines.push('- Hand-crafted colour/shape/texture features cannot fully separate look-alikes (red pepper vs. tomato, cabbage vs. green apple, white milk carton vs. white yogurt tub).');
lines.push('- The fridge test set comes from a handful of public projects; several were shot in one fridge, so results on other fridges may differ. Labels are partly incomplete (unlabelled items count as false positives, which lowers measured precision).');
lines.push('- The app compensates with the "Is this in your fridge?" question for uncertain items and lets parents remove or add items.', '');

lines.push('## 8. Reproduce', '');
lines.push('```bash\nROBOFLOW_API_KEY=... npm run fetch-data -- --roboflow\nnpm run fetch-openimages\nnpm run make-eval\nnpm run train\nnpm run tune\nnpm run report\n```', '');

await writeFile(join(ROOT, 'eval', 'REPORT.md'), lines.join('\n'));
console.log(`✅ Wrote eval/REPORT.md (${exps.length} experiments)`);
