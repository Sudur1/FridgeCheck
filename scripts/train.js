#!/usr/bin/env node
// FridgeCheck trainer:  npm run train
//
// 1. Builds a feature dataset from
//      • real datasets found in ./datasets (YOLO exports or folder-per-class)
//      • procedural images (items, egg trays, cartons, whole fridge scenes)
// 2. Trains the CART Decision Tree, reports held-out accuracy, saves the model.
// 3. Mines shopping baskets with Apriori and saves the association rules.
//
// Options:  --quick (smaller synthetic set)   --no-synth (real data only)

import { readdir, readFile, writeFile, mkdir, stat } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { join, extname, basename, dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { extractFeatures, FEATURE_NAMES, BOW_NAMES, BOW_K, DESC_DIM, encodeBow } from '../public/js/ml/features.js';
import { kmeans } from '../public/js/ml/kmeans.js';
import { DecisionTree } from '../public/js/ml/decisionTree.js';
import { RandomForest } from '../public/js/ml/randomForest.js';
import { apriori } from '../public/js/ml/apriori.js';
import { itemCrop, backgroundCrop, composeFridge, ITEM_IDS, createImage, paintFridgeBackground, rect } from '../public/js/ml/synth.js';
import { proposeRegions, downscale, iou } from '../public/js/ml/detector.js';
import { CLASSES, BACKGROUND, normalizeItem, isDetectable, ALL_ITEMS } from '../public/js/ml/labels.js';
import { mulberry32, cropResize, rgbToLab } from '../public/js/ml/color.js';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const DATASETS = process.env.DATASETS_DIR || join(ROOT, 'datasets');
const MODELS = join(ROOT, 'public', 'models');
const args = new Set(process.argv.slice(2));
const QUICK = args.has('--quick');
const SYNTH = !args.has('--no-synth');
const FOREST = !args.has('--single-tree'); // Random Forest of decision trees by default
const FRESH = args.has('--fresh'); // ignore the feature cache
const N_TREES = Number(process.env.TREES) || 30;
const REAL_CAP = Number(process.env.REAL_PER_CLASS) || 1500;
const REAL_BG_CAP = 9000;
const ALL_FEATURES = [...FEATURE_NAMES, ...BOW_NAMES];
// Which photo a sample came from: crops of one photo must all land on the same side of the
// train/test split, otherwise the held-out score is flattered by near-identical crops.
let GROUP = null;
// Real fridge photos kept for hard-negative mining after the first forest is trained
const MINE = [];
// Class names in fridge datasets that are not food we could learn from
const GENERIC = new Set(['objects', 'object', 'arm', '#', 'food', 'fridge products', 'i', 'nan', 'utensil', 'spices', 'nothing']);

const log = (...m) => console.log(' ', ...m);
const IMG_EXT = new Set(['.jpg', '.jpeg', '.png', '.webp', '.bmp']);

// ---------------------------------------------------------------- real datasets
let sharp = null;
async function loadSharp() {
  if (sharp !== null) return sharp;
  try {
    sharp = (await import('sharp')).default;
  } catch {
    sharp = false;
  }
  return sharp;
}

async function decode(file, maxSide = 200) {
  const s = await loadSharp();
  const { data, info } = await s(file).rotate().resize(maxSide, maxSide, { fit: 'inside' }).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  return { width: info.width, height: info.height, data: new Uint8ClampedArray(data.buffer, data.byteOffset, data.length) };
}

async function walk(dir, out = []) {
  for (const e of await readdir(dir, { withFileTypes: true })) {
    if (e.name.startsWith('.')) continue;
    const p = join(dir, e.name);
    if (e.isDirectory()) await walk(p, out);
    else out.push(p);
  }
  return out;
}

/** Map a dataset class name ("Arla-Standard-Milk", "MILK", "egg") to a FridgeCheck class. */
function mapLabel(name) {
  const id = normalizeItem(String(name).replace(/[-_]/g, ' '));
  return id && isDetectable(id) ? id : null;
}

function parseYoloNames(yaml) {
  const inline = yaml.match(/names:\s*\[(.*?)\]/s);
  if (inline) return inline[1].split(',').map((s) => s.trim().replace(/^['"]|['"]$/g, ''));
  const block = yaml.match(/names:\s*\n((?:\s+.*\n?)+)/);
  if (!block) return [];
  return block[1]
    .split('\n')
    .map((l) => l.trim())
    .filter(Boolean)
    .map((l) => l.replace(/^-\s*|^\d+:\s*/, '').replace(/^['"]|['"]$/g, ''));
}

/** YOLO row -> [class, cx, cy, w, h]; polygon rows (class x1 y1 x2 y2 ...) become their bounding box. */
export function polyToBox(r) {
  if (r.length === 5) return r;
  if (r.length < 7 || r.length % 2 === 0) return null;
  const xs = r.slice(1).filter((_, i) => i % 2 === 0), ys = r.slice(1).filter((_, i) => i % 2 === 1);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  return [r[0], (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0];
}

async function loadYolo(dir, files, push) {
  const yamlFile = files.find((f) => basename(f) === 'data.yaml');
  const names = parseYoloNames(await readFile(yamlFile, 'utf8'));
  // 'background' = real food we don't track (mushrooms, potatoes...): a hard negative
  const rf = basename(dir).startsWith('roboflow-');
  // In fridge datasets, food we don't track (spinach is tracked as lettuce, but corn, onions,
  // mushrooms...) is a useful hard negative: real food that must NOT be called one of our items.
  const mapped = names.map((n) => (n === BACKGROUND ? BACKGROUND : mapLabel(n) || (rf && !GENERIC.has(String(n).toLowerCase().replace(/[-_]/g, ' ').trim()) ? BACKGROUND : null)));
  log(`  YOLO ${basename(dir)}: ${names.length} classes, ${mapped.filter(Boolean).length} map to FridgeCheck items`);
  // Roboflow valid/ and test/ splits are never trained on: they become eval/fridge-valid (tuning)
  // and eval/fridge-test (the final, untouched report) via `npm run make-eval`
  const images = files.filter((f) => IMG_EXT.has(extname(f).toLowerCase()) && f.includes('/images/') && !(rf && /\/(valid|test)\//.test(f)));
  const rand = mulberry32(99);
  let n = 0, fridges = 0;
  for (const imgFile of images) {
    const labelFile = imgFile.replace('/images/', '/labels/').replace(/\.[^.]+$/, '.txt');
    if (!existsSync(labelFile)) continue;
    const text = await readFile(labelFile, 'utf8');
    const fridge = rf || text.includes('# fridge');
    const rows = text.split('\n').filter((r) => r.trim() && !r.startsWith('#')).map((r) => polyToBox(r.trim().split(/\s+/).map(Number))).filter(Boolean);
    if (!fridge && !rows.some((r) => mapped[r[0]])) continue;
    let full;
    try { full = await decode(imgFile, 320); } catch { continue; }
    GROUP = imgFile;
    if (rf) MINE.push({ file: imgFile, rows, mapped });
    // work at the same resolution the app's detector uses
    const { img } = downscale(full);
    const gts = rows.map(([c, cx, cy, w, h]) => ({
      label: mapped[c],
      box: { x: (cx - w / 2) * img.width, y: (cy - h / 2) * img.height, w: w * img.width, h: h * img.height },
    }));
    for (const g of gts) if (g.label && g.box.w >= 10 && g.box.h >= 10) push(g.label, img, padBox(g.box, img), 'real');
    // keep cut-outs of real items for copy-paste fridge scenes
    for (const g of gts) {
      if (!g.label || g.label === BACKGROUND || g.box.w < 20 || g.box.h < 20) continue;
      if ((CUTOUTS[g.label] ||= []).length >= CUTOUTS_PER_CLASS) continue;
      const b = { x: Math.max(0, g.box.x), y: Math.max(0, g.box.y), w: Math.min(img.width - Math.max(0, g.box.x), g.box.w), h: Math.min(img.height - Math.max(0, g.box.y), g.box.h) };
      const sc = 80 / Math.max(b.w, b.h);
      CUTOUTS[g.label].push(cropResize(img, b, Math.max(8, Math.round(b.w * sc)), Math.max(8, Math.round(b.h * sc))));
    }

    // R-CNN style: label the detector's own K-Means proposals against the real boxes
    const { boxes } = proposeRegions(img);
    let pos = 0, neg = 0;
    const maxNeg = fridge ? 10 : 3;
    for (const b of boxes.sort(() => rand() - 0.5)) {
      let best = 0, bestLabel = null, covered = 0;
      for (const g of gts) {
        const o = iou(g.box, b);
        if (o > best) { best = o; bestLabel = g.label; }
        if (coverage(g.box, b) > 0.5) covered++;
      }
      if (best >= 0.55 && covered <= 1 && bestLabel && pos < 4) { push(bestLabel, img, padBox(b, img), 'real'); pos++; }
      else if ((covered >= 2 || (best < 0.1 && covered === 0)) && neg < maxNeg) { push(BACKGROUND, img, padBox(b, img), 'real'); neg++; }
    }
    GROUP = null;
    n++;
    if (fridge) fridges++;
    if (n % 250 === 0) process.stdout.write(`\r    ${n} photos...`);
  }
  if (n >= 250) process.stdout.write('\r');
  log(`  YOLO ${basename(dir)}: ${n} photos used (${fridges} real fridge interiors)`);
}

async function loadFolderPerClass(dir, files, push) {
  const images = files.filter((f) => IMG_EXT.has(extname(f).toLowerCase()));
  let used = 0;
  for (const f of images) {
    // closest folder name that maps to a known item wins
    const parts = f.slice(dir.length + 1).split('/').slice(0, -1).reverse();
    const label = parts.map(mapLabel).find(Boolean);
    if (!label) continue;
    let img;
    try { img = await decode(f); } catch { continue; }
    // the product is usually in the middle; the edges are shop clutter
    const box = { x: img.width * 0.08, y: img.height * 0.08, w: img.width * 0.84, h: img.height * 0.84 };
    if (push(label, img, box, 'real')) used++;
  }
  log(`  folders ${basename(dir)}: ${used} images used`);
}

async function loadRealDatasets(push) {
  if (!existsSync(DATASETS)) return;
  const dirs = (await readdir(DATASETS, { withFileTypes: true })).filter((d) => d.isDirectory());
  if (!dirs.length) return;
  if (!(await loadSharp())) {
    log('⚠️  Found datasets but the optional "sharp" image decoder is not installed. Run `npm install` and retrain.');
    return;
  }
  // boxed, in-context datasets (YOLO) first so they fill the per-item quota before shop close-ups
  const sets = [];
  for (const d of dirs) {
    if (['groceries', 'instacart'].includes(d.name) || d.name.startsWith('_')) continue;
    const dir = join(DATASETS, d.name);
    const files = await walk(dir);
    sets.push({ dir, files, yolo: files.some((f) => basename(f) === 'data.yaml') });
  }
  // real fridge interiors first, then other boxed photos, then shop close-ups (per-item quota)
  const rank = (x) => (basename(x.dir).startsWith('roboflow-') ? 2 : x.yolo ? 1 : 0);
  sets.sort((a, b) => rank(b) - rank(a));
  for (const s of sets) await (s.yolo ? loadYolo : loadFolderPerClass)(s.dir, s.files, push);
}

// ---------------------------------------------------------------- synthetic data
function synthCrops(push) {
  const perClass = QUICK ? 50 : 150;
  let seed = 1000;
  for (const id of ITEM_IDS) {
    // extra examples for the hard cases: egg trays and milk cartons
    const n = id === 'eggs' || id === 'milk' ? perClass * 2 : perClass;
    for (let i = 0; i < n; i++) {
      const img = itemCrop(id, seed++, 48 + (i % 5) * 12);
      push(id, img, { x: 0, y: 0, w: img.width, h: img.height }, 'synth');
    }
  }
  for (let i = 0; i < perClass * 3; i++) {
    const img = backgroundCrop(seed++);
    push(BACKGROUND, img, { x: 0, y: 0, w: img.width, h: img.height }, 'synth');
  }
}

/** R-CNN-style labels: run the real proposal stage on fridge scenes and label each box by IoU. */
// ---------------------------------------------------------------- copy-paste fridge scenes
// Real item cut-outs pasted onto bright fridge shelves with lighting changes, so the
// forest sees real bananas / eggs / peppers in the setting the app is used in.
const CUTOUTS = {};
const CUTOUTS_PER_CLASS = 140;

function pasteCutout(dst, src, x0, y0, w, h, rand) {
  // photometric jitter: studio-bright fridge light, a bit more saturation
  const bright = 0.95 + rand() * 0.3, sat = 0.9 + rand() * 0.3, con = 0.92 + rand() * 0.2;
  // soft mask: pixels that differ from the cut-out's own border colour are the item
  const S = src.width, H = src.height, d = src.data;
  const border = [];
  for (let x = 0; x < S; x++) border.push(x, (H - 1) * S + x);
  for (let y = 0; y < H; y++) border.push(y * S, y * S + S - 1);
  const labs = border.map((i) => rgbToLab(d[i * 4], d[i * 4 + 1], d[i * 4 + 2]));
  const med = [0, 1, 2].map((c) => labs.map((l) => l[c]).sort((a, b) => a - b)[labs.length >> 1]);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const sx = Math.min(S - 1, Math.floor((x / w) * S)), sy = Math.min(H - 1, Math.floor((y / h) * H));
      const si = (sy * S + sx) * 4;
      const lab = rgbToLab(d[si], d[si + 1], d[si + 2]);
      const dE = Math.hypot(lab[0] - med[0], lab[1] - med[1], lab[2] - med[2]);
      // keep the centre of the box even if it matches the border (white eggs on white)
      const cx = Math.abs(x / w - 0.5) * 2, cy = Math.abs(y / h - 0.5) * 2;
      const core = Math.max(0, 1 - Math.max(cx, cy) * 1.4);
      const alpha = Math.min(1, Math.max(core, (dE - 8) / 18));
      if (alpha <= 0) continue;
      const dx = Math.round(x0 + x), dy = Math.round(y0 + y);
      if (dx < 0 || dy < 0 || dx >= dst.width || dy >= dst.height) continue;
      const di = (dy * dst.width + dx) * 4;
      const r = d[si], g = d[si + 1], b = d[si + 2], grey = (r + g + b) / 3;
      const px = [r, g, b].map((v) => Math.max(0, Math.min(255, ((grey + (v - grey) * sat) * bright - 128) * con + 128)));
      for (let c = 0; c < 3; c++) dst.data[di + c] = dst.data[di + c] * (1 - alpha) + px[c] * alpha;
    }
  }
}

function pasteScenes(push) {
  const labels = Object.keys(CUTOUTS).filter((k) => CUTOUTS[k].length >= 5);
  if (!labels.length) return 0;
  const scenes = QUICK ? 60 : 420;
  const rand = mulberry32(8080);
  let made = 0;
  for (let sIdx = 0; sIdx < scenes; sIdx++) {
    const W = 220 + Math.floor(rand() * 60), H = 320;
    const img = createImage(W, H);
    paintFridgeBackground(img, rand);
    const shelves = 3 + Math.floor(rand() * 2), shelfH = H / shelves;
    const gts = [];
    for (let sh = 0; sh < shelves; sh++) {
      const floor = (sh + 1) * shelfH - 4;
      rect(img, 0, floor, W, 4, [250, 252, 255], { alpha: 0.8, shade: 0 });
      rect(img, 0, floor + 4, W, 2, [150, 160, 170], { alpha: 0.5, shade: 0 });
      let x = 4 + rand() * 10;
      while (x < W - 30) {
        const label = labels[Math.floor(rand() * labels.length)];
        const cut = CUTOUTS[label][Math.floor(rand() * CUTOUTS[label].length)];
        let h = shelfH * (0.4 + rand() * 0.45);
        let w = h * (cut.width / cut.height);
        if (w > W * 0.5) { w = W * 0.5; h = w * (cut.height / cut.width); }
        if (x + w > W - 4) break;
        const y = floor - h;
        pasteCutout(img, cut, x, y, Math.round(w), Math.round(h), rand);
        gts.push({ label, box: { x, y, w, h } });
        x += w + 2 + rand() * 18;
      }
    }
    if (sIdx < 3 && process.env.DEBUG_PASTE && sharp) {
      sharp(Buffer.from(img.data), { raw: { width: W, height: H, channels: 4 } }).png().toFile(`${process.env.DEBUG_PASTE}/paste-${sIdx}.png`);
    }
    if (process.env.DEBUG_PASTE_ONLY) { made++; continue; }
    labelScene(img, gts, push, 'paste', rand);
    made++;
  }
  return made;
}

/** R-CNN style labelling of the detector's own proposals against known boxes. */
function labelScene(img, gts, push, from, rand) {
  for (const g of gts) push(g.label, img, padBox(g.box, img), from);
  const { boxes } = proposeRegions(img);
  let bg = 0, multi = 0;
  for (const b of boxes) {
    let best = 0, bestId = null, covered = 0;
    for (const g of gts) {
      const o = iou(g.box, b);
      if (o > best) { best = o; bestId = g.label; }
      if (coverage(g.box, b) > 0.5) covered++;
    }
    const pb = padBox(b, img);
    if (covered >= 2 && multi < 8) { push(BACKGROUND, img, pb, from); multi++; }
    else if (best >= 0.55 && covered <= 1) push(bestId, img, pb, from);
    else if (best < 0.15 && covered === 0 && bg < 8 && rand() < 0.6) { push(BACKGROUND, img, pb, from); bg++; }
  }
}

function synthScenes(push) {
  const scenes = QUICK ? 25 : 160;
  const rand = mulberry32(4242);
  for (let s = 0; s < scenes; s++) {
    const { img: full, truth } = composeFridge(77000 + s, { width: 480 + (s % 3) * 60, height: 640 });
    const { img, scale } = downscale(full);
    const gts = truth.map((t) => ({ id: t.id, box: { x: t.box.x * scale, y: t.box.y * scale, w: t.box.w * scale, h: t.box.h * scale } }));
    // ground-truth boxes themselves (with padding like the detector)
    for (const g of gts) push(g.id, img, padBox(g.box, img), 'scene');
    const { boxes } = proposeRegions(img);
    let bg = 0, multi = 0;
    for (const b of boxes) {
      const pb = padBox(b, img);
      let best = 0, bestId = null, covered = 0;
      for (const g of gts) {
        const o = iou(g.box, b);
        if (o > best) { best = o; bestId = g.id; }
        if (coverage(g.box, b) > 0.5) covered++;
      }
      // a box spanning several items is NOT an item: teach the tree to reject it
      if (covered >= 2 && multi < 12) { push(BACKGROUND, img, pb, 'scene'); multi++; }
      else if (best >= 0.55 && covered <= 1) push(bestId, img, pb, 'scene');
      else if (best < 0.2 && covered === 0 && bg < 16 && rand() < 0.7) { push(BACKGROUND, img, pb, 'scene'); bg++; }
    }
  }
}

/** fraction of box `g` that lies inside box `b` */
function coverage(g, b) {
  const x0 = Math.max(g.x, b.x), y0 = Math.max(g.y, b.y);
  const x1 = Math.min(g.x + g.w, b.x + b.w), y1 = Math.min(g.y + g.h, b.y + b.h);
  return (Math.max(0, x1 - x0) * Math.max(0, y1 - y0)) / (g.w * g.h || 1);
}

function padBox(box, img, p = 0.08) {
  const dx = box.w * p, dy = box.h * p;
  const x = Math.max(0, box.x - dx), y = Math.max(0, box.y - dy);
  return { x, y, w: Math.min(img.width, box.x + box.w + dx) - x, h: Math.min(img.height, box.y + box.h + dy) - y };
}

// ---------------------------------------------------------------- tree training
/** Split by photo: every crop of one photo goes to the same side. */
function groupSplit(group, testFrac) {
  const tr = [], te = [];
  const h = (s2) => [...s2].reduce((a, ch) => (a * 31 + ch.charCodeAt(0)) >>> 0, 11);
  group.forEach((g, i) => ((h(g) % 1000) / 1000 < testFrac ? te : tr).push(i));
  return { tr, te };
}

function stratifiedSplit(X, y, testFrac, rand) {
  const byClass = new Map();
  y.forEach((c, i) => (byClass.get(c) || byClass.set(c, []).get(c)).push(i));
  const tr = [], te = [];
  for (const idx of byClass.values()) {
    for (let i = idx.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
    const cut = Math.round(idx.length * testFrac);
    te.push(...idx.slice(0, cut)); tr.push(...idx.slice(cut));
  }
  return { tr, te };
}

function evaluate(tree, X, y, idx) {
  let ok = 0;
  const per = {};
  for (const i of idx) {
    const p = tree.predict(X[i]).label;
    per[y[i]] = per[y[i]] || { n: 0, ok: 0 };
    per[y[i]].n++;
    if (p === y[i]) { ok++; per[y[i]].ok++; }
  }
  return { accuracy: ok / idx.length, perClass: Object.fromEntries(Object.entries(per).map(([k, v]) => [k, +(v.ok / v.n).toFixed(3)])) };
}

// ---------------------------------------------------------------- baskets / Apriori
const BUNDLES = [
  { p: 0.55, items: ['milk', 'eggs', 'bread', 'butter'], keep: 0.7 },
  { p: 0.35, items: ['milk', 'cereal', 'banana'], keep: 0.75 },
  { p: 0.3, items: ['bread', 'cheese', 'meat', 'lettuce', 'tomato'], keep: 0.6 },
  { p: 0.3, items: ['pasta', 'ketchup', 'cheese', 'meat', 'onion'], keep: 0.6 },
  { p: 0.25, items: ['tortillas', 'meat', 'cheese', 'tomato', 'lettuce', 'pepper'], keep: 0.6 },
  { p: 0.4, items: ['apple', 'banana', 'orange', 'grapes'], keep: 0.55 },
  { p: 0.35, items: ['yogurt', 'strawberry', 'juice', 'cheese'], keep: 0.55 },
  { p: 0.2, items: ['flour', 'sugar', 'eggs', 'butter', 'milk'], keep: 0.75 },
  { p: 0.25, items: ['chicken', 'rice', 'broccoli', 'carrot'], keep: 0.6 },
  { p: 0.2, items: ['peanutbutter', 'jam', 'bread'], keep: 0.7 },
  { p: 0.2, items: ['coffee', 'milk', 'sugar'], keep: 0.6 },
  { p: 0.15, items: ['chips', 'soda', 'cookies'], keep: 0.6 },
  { p: 0.25, items: ['potato', 'onion', 'carrot', 'meat'], keep: 0.55 },
  { p: 0.15, items: ['lemon', 'water', 'tea'], keep: 0.6 },
  { p: 0.12, items: ['diapers', 'juice', 'yogurt', 'banana'], keep: 0.55 },
];

function seedBaskets(n = 4000) {
  const rand = mulberry32(2024);
  const ids = ALL_ITEMS.map((i) => i.id);
  const baskets = [];
  for (let b = 0; b < n; b++) {
    const set = new Set();
    for (const bundle of BUNDLES) {
      if (rand() > bundle.p * 0.6) continue;
      for (const it of bundle.items) if (rand() < bundle.keep) set.add(it === 'chicken' ? 'meat' : it);
    }
    const extras = Math.floor(rand() * 3);
    for (let e = 0; e < extras; e++) set.add(ids[Math.floor(rand() * ids.length)]);
    if (set.size) baskets.push([...set]);
  }
  return baskets;
}

function parseCSV(text) {
  const lines = text.split(/\r?\n/).filter(Boolean);
  const header = lines.shift().split(',').map((h) => h.trim().replace(/"/g, ''));
  return lines.map((l) => {
    const cells = l.match(/("([^"]|"")*"|[^,]*)(,|$)/g).map((c) => c.replace(/,$/, '').replace(/^"|"$/g, ''));
    return Object.fromEntries(header.map((h, i) => [h, cells[i]]));
  });
}

async function realBaskets() {
  const out = [];
  const g = join(DATASETS, 'groceries');
  if (existsSync(g)) {
    for (const f of (await readdir(g)).filter((f) => f.endsWith('.csv'))) {
      const rows = parseCSV(await readFile(join(g, f), 'utf8'));
      const groups = new Map();
      for (const r of rows) {
        const k = `${r.Member_number}|${r.Date}`;
        const id = normalizeItem(r.itemDescription || '');
        if (id) (groups.get(k) || groups.set(k, new Set()).get(k)).add(id);
      }
      for (const s of groups.values()) out.push([...s]);
      log(`  Groceries CSV ${f}: ${groups.size} baskets`);
    }
  }
  const ic = join(DATASETS, 'instacart');
  if (existsSync(join(ic, 'products.csv')) && existsSync(join(ic, 'order_products__prior.csv'))) {
    const products = new Map(parseCSV(await readFile(join(ic, 'products.csv'), 'utf8')).map((p) => [p.product_id, normalizeItem(p.product_name)]));
    const text = await readFile(join(ic, 'order_products__prior.csv'), 'utf8');
    const orders = new Map();
    let i = 0;
    for (const line of text.split('\n')) {
      if (!i++ || !line) continue;
      const [order, product] = line.split(',');
      if (orders.size > 150000 && !orders.has(order)) continue; // sample for speed
      const id = products.get(product);
      if (id) (orders.get(order) || orders.set(order, new Set()).get(order)).add(id);
    }
    for (const s of orders.values()) out.push([...s]);
    log(`  Instacart: ${orders.size} baskets`);
  }
  return out;
}

// ---------------------------------------------------------------- main
/** Cheap fingerprint of ./datasets: folder names + file counts. */
async function datasetFingerprint() {
  if (!existsSync(DATASETS)) return [];
  const out = [];
  for (const d of (await readdir(DATASETS, { withFileTypes: true })).filter((e) => e.isDirectory() && !e.name.startsWith('_'))) {
    const files = await walk(join(DATASETS, d.name));
    let labelBytes = 0;
    for (const f of files) if (f.endsWith('.txt') || f.endsWith('.yaml')) labelBytes += (await stat(f)).size;
    out.push([d.name, files.length, labelBytes]);
  }
  return out;
}

async function main() {
  const t0 = Date.now();
  console.log(`\n🧊 FridgeCheck training — K-Means · ${FOREST ? 'Random Forest of Decision Trees' : 'Decision Tree'} · Apriori\n`);
  const X = [], y = [], src = [], group = [], DESC = [];
  const perClassReal = {};
  let uid = 0;
  const push = (label, img, box, from) => {
    if (from === 'real') {
      perClassReal[label] = (perClassReal[label] || 0) + 1;
      if (perClassReal[label] > (label === BACKGROUND ? REAL_BG_CAP : REAL_CAP)) return false;
    }
    const f = extractFeatures(img, box, { withDesc: true });
    DESC.push(f.desc);
    X.push(Array.from(f)); y.push(label); src.push(from); group.push(GROUP || `s${uid++}`);
    return true;
  };

  // Feature extraction is the slow part (~10 min): cache it, keyed on features + datasets.
  const cacheFile = join(DATASETS, '_cache', 'features.json');
  const cacheKey = JSON.stringify({ v: 'bow-fridge-2-poly', f: FEATURE_NAMES, c: CLASSES, q: QUICK, s: SYNTH, d: await datasetFingerprint() });
  let cached = null;
  if (!FRESH && existsSync(cacheFile)) {
    try {
      const c = JSON.parse(await readFile(cacheFile, 'utf8'));
      if (c.key === cacheKey) cached = c;
    } catch { /* corrupt cache: rebuild */ }
  }
  if (cached) {
    X.push(...cached.X); y.push(...cached.y); src.push(...cached.src); group.push(...cached.group);
    const buf = Buffer.from(cached.desc, 'base64');
    const per = buf.length / cached.X.length;
    for (let i = 0; i < cached.X.length; i++) DESC.push(new Uint8Array(buf.buffer, buf.byteOffset + i * per, per));
    MINE.push(...cached.mine);
    log(`⚡ Using cached features for ${X.length} samples (run with --fresh to rebuild)`);
  } else {
    log('📂 Looking for real datasets in ./datasets ...');
    await loadRealDatasets(push);
    const rc = src.filter((s) => s === 'real').length;
    log(rc ? `   ${rc} real samples` : '   none yet (run `npm run fetch-data` to download)');
    log('📋 Pasting real item cut-outs onto bright fridge shelves (copy-paste scenes) ...');
    const ps = pasteScenes(push);
    log(`   ${ps} scenes, ${src.filter((x) => x === 'paste').length} samples`);
    if (process.env.DEBUG_PASTE_ONLY) { await new Promise((r) => setTimeout(r, 1500)); process.exit(0); }
    if (SYNTH) {
      log('🎨 Painting procedural item crops (extra egg trays + milk cartons) ...');
      synthCrops(push);
      log('🏠 Composing fridge scenes and labelling K-Means proposals by IoU ...');
      synthScenes(push);
    }
    await mkdir(dirname(cacheFile), { recursive: true });
    const descAll = Buffer.concat(DESC.map((d) => Buffer.from(d.buffer, d.byteOffset, d.length)));
    await writeFile(cacheFile, JSON.stringify({ key: cacheKey, X, y, src, group, mine: MINE, desc: descAll.toString('base64') }));
  }
  const realCount = src.filter((s) => s === 'real').length;
  if (!X.length) throw new Error('No training data. Add datasets or drop --no-synth.');

  // ---- K-Means visual words: cluster local descriptors sampled evenly across classes
  log(`🎨 Learning ${BOW_K} visual words with K-Means on local patch descriptors ...`);
  const crand = mulberry32(17);
  const byCls = {};
  y.forEach((c, i) => (byCls[c] ||= []).push(i));
  const pts = [];
  const perCls = Math.ceil(8000 / Object.keys(byCls).length);
  for (const idx of Object.values(byCls)) {
    for (let t = 0; t < perCls * 2; t++) {
      const d = DESC[idx[Math.floor(crand() * idx.length)]];
      const cell = Math.floor(crand() * (d.length / DESC_DIM));
      pts.push(Array.from(d.subarray(cell * DESC_DIM, (cell + 1) * DESC_DIM)));
      if (t % 2) { const c2 = Math.floor(crand() * (d.length / DESC_DIM)); pts.push(Array.from(d.subarray(c2 * DESC_DIM, (c2 + 1) * DESC_DIM))); }
    }
  }
  const km = kmeans(pts, BOW_K, { maxIter: 40, seed: 5 });
  const codebook = km.centroids.map((c) => c.map((v) => +v.toFixed(2)));
  log(`   ${pts.length} descriptors → ${codebook.length} words`);
  for (let i = 0; i < X.length; i++) X[i] = [...X[i], ...encodeBow(DESC[i], codebook)];

  const counts = {};
  y.forEach((c) => (counts[c] = (counts[c] || 0) + 1));
  log(`📊 ${X.length} samples, ${Object.keys(counts).length} classes, ${ALL_FEATURES.length} features`);

  const { tr, te } = groupSplit(group, 0.2);
  const MINE_MAX = Number(process.env.MINE_PHOTOS) || 2500;
  let params = { maxDepth: 18, minSamplesSplit: 6, minSamplesLeaf: 3, classes: CLASSES, featureNames: ALL_FEATURES };
  let makeModel;
  if (FOREST) {
    const fp = { nTrees: N_TREES, maxDepth: 26, minSamplesLeaf: 3, classes: CLASSES, featureNames: ALL_FEATURES, seed: 3, balanced: !args.has('--unbalanced') };
    makeModel = (label) => {
      const f = new RandomForest(fp);
      return { fit: (Xs, ys) => f.fit(Xs, ys, (d, n) => process.stdout.write(`\r   ${label}: tree ${d}/${n}   `)) && (process.stdout.write('\n'), f) };
    };
    log(`🌲 Training Random Forest: ${N_TREES} decision trees, each on a ${fp.balanced ? 'class-balanced ' : ''}bootstrap sample, ~${Math.round(Math.sqrt(ALL_FEATURES.length))} random features per split`);
  } else {
    if (!QUICK) {
      // pick tree size on a validation slice of the training data (the test slice stays untouched)
      const vrand = mulberry32(5);
      const shuffledTr = [...tr].sort(() => vrand() - 0.5);
      const cut = Math.round(shuffledTr.length * 0.15);
      const val = shuffledTr.slice(0, cut), fitIdx = shuffledTr.slice(cut);
      const valReal = val.filter((i) => src[i] === 'real');
      const scoreOn = valReal.length > 200 ? valReal : val;
      log(`🔧 Tuning tree size on ${scoreOn.length} ${scoreOn === valReal ? 'real' : ''} validation samples ...`);
      let bestScore = -1;
      for (const maxDepth of [18, 24, 30]) {
        for (const minSamplesLeaf of [2, 5]) {
          const p = { ...params, maxDepth, minSamplesLeaf, minSamplesSplit: minSamplesLeaf * 2 };
          const t = new DecisionTree(p).fit(fitIdx.map((i) => X[i]), fitIdx.map((i) => y[i]));
          const acc = evaluate(t, X, y, scoreOn).accuracy;
          log(`   depth ${maxDepth}, min leaf ${minSamplesLeaf}: ${(acc * 100).toFixed(1)}%`);
          if (acc > bestScore) { bestScore = acc; params = p; }
        }
      }
      log(`   → using depth ${params.maxDepth}, min leaf ${params.minSamplesLeaf}`);
    }
    makeModel = () => ({ fit: (Xs, ys) => new DecisionTree(params).fit(Xs, ys) });
    log('🌳 Training Decision Tree (CART, Gini) ...');
  }
  // ---- hard-negative mining (Dalal & Triggs style): a first forest scans real fridge photos;
  // every region it wrongly calls food becomes a new "background" example, then we retrain.
  if (FOREST && MINE.length && !args.has('--no-mine')) {
    const minedFile = join(DATASETS, '_cache', 'mined.json');
    let mined = null;
    if (!FRESH && existsSync(minedFile)) {
      try { const m = JSON.parse(await readFile(minedFile, 'utf8')); if (m.key === cacheKey) mined = m; } catch { /* rebuild */ }
    }
    if (!mined) {
      log(`⛏  Hard-negative mining on up to ${Math.min(MINE.length, MINE_MAX)} real fridge photos ...`);
      const miner = new RandomForest({ nTrees: 12, maxDepth: 26, minSamplesLeaf: 3, classes: CLASSES, featureNames: ALL_FEATURES, seed: 9, balanced: true }).fit(X, y);
      mined = { key: cacheKey, X: [], group: [] };
      const mrand = mulberry32(77);
      const list = [...MINE].sort(() => mrand() - 0.5).slice(0, MINE_MAX);
      let done = 0;
      for (const m of list) {
        let full;
        try { full = await decode(m.file, 320); } catch { continue; }
        const { img } = downscale(full);
        const gts = m.rows.map(([, cx, cy, w, h]) => ({ x: (cx - w / 2) * img.width, y: (cy - h / 2) * img.height, w: w * img.width, h: h * img.height }));
        let got = 0;
        for (const b of proposeRegions(img).boxes.sort(() => mrand() - 0.5)) {
          if (got >= 4) break;
          if (gts.some((g) => iou(g, b) >= 0.25 || coverage(g, b) > 0.5)) continue; // overlaps real food: not a clean negative
          const box = padBox(b, img);
          const f = extractFeatures(img, box, { withDesc: true });
          const row = [...Array.from(f), ...encodeBow(f.desc, codebook)];
          const p = miner.predict(row);
          if (p.label !== BACKGROUND && p.confidence >= 0.3) { mined.X.push(row); mined.group.push(m.file); got++; }
        }
        if (++done % 100 === 0) process.stdout.write(`\r    ${done} photos, ${mined.X.length} hard negatives   `);
      }
      process.stdout.write('\r');
      await writeFile(minedFile, JSON.stringify(mined));
    }
    log(`   ${mined.X.length} hard negatives added (regions the first forest wrongly called food)`);
    for (let i = 0; i < mined.X.length; i++) { X.push(mined.X[i]); y.push(BACKGROUND); src.push('real'); group.push(mined.group[i]); }
    const again = groupSplit(group, 0.2);
    tr.length = 0; te.length = 0; tr.push(...again.tr); te.push(...again.te);
  }

  const evalTree = makeModel('test run').fit(tr.map((i) => X[i]), tr.map((i) => y[i]));
  const test = evaluate(evalTree, X, y, te);
  const train = evaluate(evalTree, X, y, tr);
  log(`   train accuracy ${(train.accuracy * 100).toFixed(1)}%   held-out accuracy ${(test.accuracy * 100).toFixed(1)}%`);
  const realTe = te.filter((i) => src[i] === 'real');
  const realEval = realTe.length ? evaluate(evalTree, X, y, realTe) : null;
  const realAcc = realEval ? realEval.accuracy : null;
  // confusion matrix on real held-out regions (rows = truth, columns = prediction)
  const confusion = {};
  for (const i of realTe) {
    const p = evalTree.predict(X[i]).label;
    ((confusion[y[i]] ||= {})[p] = (confusion[y[i]][p] || 0) + 1);
  }
  const prf = {};
  for (const c of CLASSES) {
    const tp = confusion[c]?.[c] || 0;
    const fn = Object.entries(confusion[c] || {}).reduce((a, [k, v]) => a + (k === c ? 0 : v), 0);
    const fp = Object.entries(confusion).reduce((a, [t, row]) => a + (t === c ? 0 : row[c] || 0), 0);
    if (tp + fn + fp) prf[c] = { precision: +(tp / (tp + fp || 1)).toFixed(3), recall: +(tp / (tp + fn || 1)).toFixed(3), support: tp + fn };
  }
  if (realAcc !== null) log(`   held-out accuracy on REAL photos only: ${(realAcc * 100).toFixed(1)}% (${realTe.length} samples)`);
  log('   weakest classes:', Object.entries(test.perClass).sort((a, b) => a[1] - b[1]).slice(0, 4).map(([k, v]) => `${k} ${(v * 100) | 0}%`).join(', '));

  const tree = makeModel('final').fit(X, y);
  log(`   final model: ${FOREST ? `${tree.trees.length} trees, ` : ''}depth ${tree.depth()}, ${tree.leaves()} leaves`);
  const top = tree.importance.map((v, i) => [ALL_FEATURES[i], v]).sort((a, b) => b[1] - a[1]).slice(0, 6);
  log('   most useful features:', top.map(([n, v]) => `${n} ${(v * 100).toFixed(1)}%`).join(', '));

  log('🛒 Mining shopping baskets with Apriori ...');
  const real = await realBaskets();
  const baskets = [...seedBaskets(), ...real];
  const mined = apriori(baskets, { minSupport: 0.012, minConfidence: 0.25, maxLen: 3 });
  log(`   ${baskets.length} baskets → ${mined.itemsets.length} frequent itemsets → ${mined.rules.length} rules`);
  log('   e.g.', mined.rules.slice(0, 3).map((r) => `{${r.if.join(', ')}} ⇒ ${r.then} (${(r.confidence * 100) | 0}%)`).join('   '));

  await mkdir(MODELS, { recursive: true });
  await writeFile(join(MODELS, 'tree.json'), JSON.stringify({ ...tree.toJSON(), codebook }));
  await writeFile(join(MODELS, 'rules.json'), JSON.stringify({ transactions: mined.transactions, rules: mined.rules.slice(0, 600) }));
  const metrics = {
    trainedAt: new Date().toISOString(),
    samples: X.length,
    realSamples: realCount,
    perClassCounts: counts,
    heldOutAccuracy: +test.accuracy.toFixed(4),
    realHeldOutAccuracy: realAcc === null ? null : +realAcc.toFixed(4),
    perClassAccuracy: test.perClass,
    realHeldOutSamples: realTe.length,
    realPerClass: prf,
    realConfusion: confusion,
    split: 'by photo (all regions of one photo on the same side)',
    features: ALL_FEATURES.length,
    visualWords: BOW_K,
    model: FOREST ? 'random-forest' : 'decision-tree',
    trees: FOREST ? tree.trees.length : 1,
    depth: tree.depth(),
    leaves: tree.leaves(),
    topFeatures: top.map(([n, v]) => ({ name: n, importance: +v.toFixed(4) })),
    baskets: baskets.length,
    realBaskets: real.length,
    rules: mined.rules.length,
  };
  await writeFile(join(MODELS, 'metrics.json'), JSON.stringify(metrics, null, 2));
  const size = (await stat(join(MODELS, 'tree.json'))).size;
  log(`\n✅ Saved public/models/tree.json (${(size / 1024).toFixed(0)} KB), rules.json, metrics.json in ${((Date.now() - t0) / 1000).toFixed(1)}s\n`);
}

main().catch((e) => {
  console.error('\n❌', e.message);
  process.exit(1);
});
