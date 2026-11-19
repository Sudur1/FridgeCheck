// The full "what's in my fridge?" pipeline.
//
//   photo ──► downscale ──► K-Means colour segmentation (L*a*b* + x,y)
//         ──► connected regions ──► greedy region merging (proposals)
//         ──► features ──► Decision Tree ──► egg / carton helpers
//         ──► non-max suppression ──► item list with counts

import { labPlanes, cropResize } from './color.js';
import { kmeans, assign } from './kmeans.js';
import { extractFeatures, components, countEggs, encodeBow } from './features.js';
import { DecisionTree } from './decisionTree.js';
import { loadModel } from './randomForest.js';
import { BACKGROUND } from './labels.js';

export const WORK_SIZE = 320; // big enough that single eggs survive as regions

export function downscale(img, maxSide = WORK_SIZE) {
  const s = Math.min(1, maxSide / Math.max(img.width, img.height));
  if (s === 1) return { img, scale: 1 };
  const w = Math.round(img.width * s), h = Math.round(img.height * s);
  return { img: cropResize(img, { x: 0, y: 0, w: img.width, h: img.height }, w, h), scale: s };
}

export function iou(a, b) {
  const x0 = Math.max(a.x, b.x), y0 = Math.max(a.y, b.y);
  const x1 = Math.min(a.x + a.w, b.x + b.w), y1 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x1 - x0) * Math.max(0, y1 - y0);
  return inter / (a.w * a.h + b.w * b.h - inter || 1);
}

const union = (a, b) => {
  const x = Math.min(a.x, b.x), y = Math.min(a.y, b.y);
  return { x, y, w: Math.max(a.x + a.w, b.x + b.w) - x, h: Math.max(a.y + a.h, b.y + b.h) - y };
};

const touches = (a, b, pad) =>
  a.x - pad <= b.x + b.w && b.x - pad <= a.x + a.w && a.y - pad <= b.y + b.h && b.y - pad <= a.y + a.h;

/** Sobel edge magnitude on the L* channel. */
function edgeMap(L, W, H) {
  const E = new Float32Array(W * H);
  for (let y = 1; y < H - 1; y++) {
    for (let x = 1; x < W - 1; x++) {
      const i = y * W + x;
      const gx = L[i - W + 1] + 2 * L[i + 1] + L[i + W + 1] - L[i - W - 1] - 2 * L[i - 1] - L[i + W - 1];
      const gy = L[i + W - 1] + 2 * L[i + W] + L[i + W + 1] - L[i - W - 1] - 2 * L[i - W] - L[i - W + 1];
      E[i] = Math.hypot(gx, gy);
    }
  }
  return E;
}

/** One K-Means segmentation -> list of connected regions. */
function segment(img, k, seed, edges) {
  const { width: W, height: H } = img;
  const { L, A, B } = labPlanes(img);
  const n = W * H;
  const spatial = 26 / Math.max(W, H); // keeps clusters spatially coherent
  const vec = (i) => [L[i], A[i] * 1.3, B[i] * 1.3, (i % W) * spatial * 3, ((i / W) | 0) * spatial * 3];
  // fit on a subsample, assign everything
  const sample = [];
  for (let i = 0; i < n; i += 3) sample.push(vec(i));
  const km = kmeans(sample, k, { maxIter: 18, seed });
  const all = new Array(n);
  for (let i = 0; i < n; i++) all[i] = vec(i);
  const labels = assign(all, km.centroids);
  const minArea = n * 0.0003; // small blobs are kept for row grouping (single eggs)
  const regions = [];
  for (let c = 0; c < km.centroids.length; c++) {
    const mask = new Uint8Array(n);
    // with `edges`, strong outlines cut regions apart (white carton on a white wall)
    for (let i = 0; i < n; i++) mask[i] = labels[i] === c && (!edges || edges[i] < 14) ? 1 : 0;
    for (const b of components(mask, W, H, minArea)) {
      const [l, a, bb] = km.centroids[c];
      regions.push({ box: { x: b.x, y: b.y, w: b.w, h: b.h }, area: b.area, color: [l, a / 1.3, bb / 1.3] });
    }
  }
  return { regions, labels, k: km.centroids.length };
}

/** Greedy hierarchical merging (selective search lite). Every merge is a proposal. */
function mergeRegions(regions, n, colorWeight, push, maxMerges) {
  const sim = (a, b) => {
    const dc = Math.hypot(a.color[0] - b.color[0], a.color[1] - b.color[1], a.color[2] - b.color[2]);
    const u = union(a.box, b.box);
    const fill = (a.area + b.area) / (u.w * u.h);
    const size = 1 - (a.area + b.area) / n;
    return (-dc / 60) * colorWeight + fill * 1.5 + size * 0.5;
  };
  let live = regions.slice().sort((a, b) => b.area - a.area).slice(0, 200);
  for (let m = 0; m < maxMerges && live.length > 1; m++) {
    let best = null, bestS = -Infinity;
    for (let i = 0; i < live.length; i++) {
      for (let j = i + 1; j < live.length; j++) {
        if (!touches(live[i].box, live[j].box, 2)) continue;
        const s = sim(live[i], live[j]);
        if (s > bestS) { bestS = s; best = [i, j]; }
      }
    }
    if (!best) break;
    const [i, j] = best;
    const a = live[i], b = live[j];
    const ta = a.area + b.area;
    const merged = { box: union(a.box, b.box), area: ta, color: a.color.map((v, q) => (v * a.area + b.color[q] * b.area) / ta) };
    live = live.filter((_, q) => q !== i && q !== j);
    if (merged.box.w * merged.box.h > n * 0.6) continue;
    live.push(merged);
    push(merged.box);
  }
}

/**
 * Rows of look-alike blobs (eggs in a tray, cucumbers, a row of tomatoes) never merge
 * by colour alone because the tray / shelf between them is a different colour.
 * Link K-Means regions that have similar colour and size and sit side by side,
 * and propose the box around each linked group.
 */
function groupRepeats(regions, n, push) {
  const cand = regions.filter((r) => r.area > n * 0.0003 && r.area < n * 0.06);
  const parent = cand.map((_, i) => i);
  const find = (i) => (parent[i] === i ? i : (parent[i] = find(parent[i])));
  for (let i = 0; i < cand.length; i++) {
    for (let j = i + 1; j < cand.length; j++) {
      const a = cand[i], b = cand[j];
      const dc = Math.hypot(a.color[0] - b.color[0], a.color[1] - b.color[1], a.color[2] - b.color[2]);
      const ratio = Math.max(a.area, b.area) / Math.min(a.area, b.area);
      if (dc > 16 || ratio > 2.5) continue;
      const ah = a.box.h, bh = b.box.h, aw = a.box.w, bw = b.box.w;
      const dy = Math.abs(a.box.y + ah / 2 - (b.box.y + bh / 2));
      const gapX = Math.max(0, Math.max(a.box.x, b.box.x) - Math.min(a.box.x + aw, b.box.x + bw));
      if (dy < 0.6 * (ah + bh) / 2 && gapX < 1.2 * (aw + bw) / 2) parent[find(i)] = find(j);
    }
  }
  const groups = new Map();
  cand.forEach((r, i) => (groups.get(find(i)) || groups.set(find(i), []).get(find(i))).push(r));
  for (const g of groups.values()) {
    if (g.length < 2) continue;
    push(g.map((r) => r.box).reduce(union));
  }
}

/**
 * K-Means segmentation + selective-search-style merging -> candidate boxes.
 * Several strategies (different k, edge cutting, colour-blind merging) are
 * combined because no single segmentation finds every item.
 * @returns {{boxes: object[], labels: Int32Array, k: number, width: number, height: number}}
 */
export function proposeRegions(img, { maxMerges = 110 } = {}) {
  const { width: W, height: H } = img;
  const n = W * H;
  const edges = edgeMap(labPlanes(img).L, W, H);
  const boxes = [];
  const push = (box) => {
    const a = box.w * box.h;
    if (a < n * 0.004 || a > n * 0.42 || box.w < 6 || box.h < 6) return;
    const asp = box.h / box.w;
    if (asp > 6 || asp < 0.15) return;
    // shelf edges / door strips: wide-and-thin across the photo, or thin full-height columns
    if (box.w > W * 0.7 && box.h < H * 0.3) return;
    if (box.h > H * 0.8 && box.w < W * 0.25) return;
    boxes.push(box);
  };
  const strategies = [
    { k: 8, seed: 5, cut: false, colorWeight: 1 },
    { k: 12, seed: 9, cut: true, colorWeight: 1 },
    { k: 8, seed: 5, cut: true, colorWeight: 0.15 },
  ];
  let first = null;
  const cache = new Map();
  for (const s of strategies) {
    const key = `${s.k}|${s.seed}|${s.cut}`;
    const seg = cache.get(key) || segment(img, s.k, s.seed, s.cut ? edges : null);
    cache.set(key, seg);
    first = first || seg;
    // the fridge wall is a giant region: never an item
    const all = seg.regions.filter((r) => r.box.w * r.box.h <= n * 0.5);
    const regions = all.filter((r) => r.area >= n * 0.0012);
    regions.forEach((r) => push(r.box));
    mergeRegions(regions, n, s.colorWeight, push, maxMerges);
    groupRepeats(all, n, push);
  }
  // de-duplicate near-identical boxes
  const unique = [];
  for (const b of boxes) if (!unique.some((u) => iou(u, b) > 0.85)) unique.push(b);
  return { boxes: unique, labels: first.labels, k: first.k, width: W, height: H };
}

/** Pad a box a little so the crop includes some background (like training crops). */
function pad(box, W, H, p = 0.08) {
  const dx = box.w * p, dy = box.h * p;
  const x = Math.max(0, box.x - dx), y = Math.max(0, box.y - dy);
  return { x, y, w: Math.min(W, box.x + box.w + dx) - x, h: Math.min(H, box.y + box.h + dy) - y };
}

export class FridgeDetector {
  constructor(treeJson, { minConfidence = 0.7, smoothing = 0.05, sureConfidence = 0.4, tta = false, listRescue = 0 } = {}) {
    // listRescue > 0: in list mode, when the top answer is not on the list, the best LIST item
    // is still reported if its probability is at least this value (tuned on fridge-valid)
    this.listRescue = listRescue;
    // personal corrections (set with setPersonal): a small Decision Tree trained on the
    // parent's own Yes/No/remove/tap answers, stored only on their device
    this.personal = null;
    this.personalExamples = [];
    // how close (RMS of per-feature z-scores) a region must be to a taught example
    // before the personal tree is trusted over the big forest
    this.personalRadius = 0.8; // chosen with npm run eval-personal (0.6 rarely fired, 1.0 let mistakes through)
    // compare on the hand-crafted features only: visual-word histograms shift with photo size,
    // colour/shape/texture stay stable between two photos of the same fridge
    this.gateDims = 0; // set on first use (needs the loaded model)
    // tta: also classify a tighter crop of every region and average the two forest votes
    // (test-time augmentation: makes the answer less sensitive to slightly-off boxes)
    this.tta = tta;
    this.smoothing = smoothing;
    this.tree = loadModel(treeJson); // single Decision Tree or Random Forest
    this.minConfidence = minConfidence;
    // detections below this are returned with sure:false so the app can ask the parent
    this.sureConfidence = sureConfidence;
    this.featureIdx = Object.fromEntries(this.tree.featureNames.map((n, i) => [n, i]));
    // K-Means codebook of "visual words" learned at training time (bag-of-visual-words features)
    this.codebook = treeJson.codebook || null;
  }

  /**
   * Teach the detector the parent's corrections.
   * @param {{x:number[], label:string}[]} examples  feature vector + correct label ('background' = "not food / wrong")
   */
  setPersonal(examples = []) {
    const valid = examples.filter((e) => Array.isArray(e.x) && e.x.length === this.tree.featureNames.length);
    // when two answers are about the same spot, keep only the newest (later in the list)
    const same = (a, b) => {
      let d = 0;
      for (let j = 0; j < 103; j++) d += Math.abs(a[j] - b[j]) / (Math.abs(a[j]) + Math.abs(b[j]) + 1e-6);
      return d / 103 < 0.03;
    };
    this.personalExamples = valid.filter((e, i) => !valid.slice(i + 1).some((later) => same(e.x, later.x)));
    if (!this.personalExamples.length) { this.personal = null; return; }
    this.personal = new DecisionTree({
      maxDepth: 10, minSamplesLeaf: 1, minSamplesSplit: 2, minGain: 0,
      classes: this.tree.classes, featureNames: this.tree.featureNames,
    }).fit(this.personalExamples.map((e) => e.x), this.personalExamples.map((e) => e.label));
  }

  /** The personal tree's answer for a region, or null when no taught example is similar enough. */
  personalAnswer(x, scaleVec) {
    if (!this.personal) return null;
    if (!this.gateDims) { const bow = this.tree.featureNames.indexOf('bow0'); this.gateDims = bow > 0 ? bow : this.tree.featureNames.length; }
    let best = null;
    for (const e of this.personalExamples) {
      let d = 0;
      for (let j = 0; j < this.gateDims; j++) { const t = (x[j] - e.x[j]) / scaleVec[j]; d += t * t; }
      d = Math.sqrt(d / this.gateDims);
      if (!best || d <= best.d) best = { d, label: e.label }; // ties: the newer answer wins
    }
    if (!best || best.d > this.personalRadius) return null;
    const p = this.personal.predict(x, 0.001);
    // the tree and the closest taught example must agree
    if (p.label !== best.label) return null;
    return { label: p.label, confidence: 0.95, helper: 'you', raw: 0.95, distance: +best.d.toFixed(3) };
  }

  /** All features the model was trained on for one region. */
  features(img, box) {
    if (!this.codebook) return extractFeatures(img, box);
    const f = extractFeatures(img, box, { withDesc: true });
    return [...f, ...encodeBow(f.desc, this.codebook)];
  }

  classify(img, box) {
    return this.classifyFeatures(this.features(img, box));
  }

  /**
   * @param {number[]} x features
   * @param {Set<string>} [allowed] only consider these items (+ background), e.g. the family's list
   */
  classifyFeatures(x, allowed, x2 = null) {
    let pred;
    if (x2) {
      const p1 = this.tree.predictProba(x, this.smoothing), p2 = this.tree.predictProba(x2, this.smoothing);
      const proba = p1.map((v, i) => (v + p2[i]) / 2);
      let b = 0;
      for (let i = 1; i < proba.length; i++) if (proba[i] > proba[b]) b = i;
      pred = { label: this.tree.classes[b], confidence: proba[b], proba };
    } else pred = this.tree.predict(x, this.smoothing);
    if (allowed && allowed.size && pred.label !== BACKGROUND && !allowed.has(pred.label)) {
      // List mode: the model's top answer must itself be on the list, unless the best
      // list item is still probable enough (listRescue). A cabbage stays "not on your list"
      // instead of being squeezed into the closest list item (apples).
      let best = null;
      for (const id of allowed) {
        const k = this.tree.classes.indexOf(id);
        if (k >= 0 && (!best || pred.proba[k] > best.p)) best = { id, p: pred.proba[k] };
      }
      if (this.listRescue > 0 && best && best.p >= this.listRescue) pred = { label: best.id, confidence: best.p, proba: pred.proba };
      else pred = { label: BACKGROUND, confidence: pred.confidence, proba: pred.proba };
    }
    const ci = this.tree.classes.indexOf('milk');
    const f = (name) => x[this.featureIdx[name]];
    // Carton helper: strong carton evidence rescues low-confidence milk calls
    // (helpers never overrule a confident "background": that is usually a box spanning several items)
    const bgSure = pred.label === BACKGROUND && pred.confidence > 0.6;
    if (!bgSure && pred.label !== 'milk' && ci >= 0 && f('cartonScore') > 0.72 && pred.proba[ci] > 0.12 && pred.confidence < 0.7) {
      return { label: 'milk', confidence: Math.max(0.55, pred.proba[ci] + 0.3), helper: 'carton', raw: pred.proba[ci], features: x };
    }
    // Egg helper: several same-sized egg blobs filling the box = eggs, even if the tree hesitates
    const ei = this.tree.classes.indexOf('eggs');
    if (!bgSure && pred.label !== 'eggs' && ei >= 0 && f('eggBlobs') >= 4 && f('eggUniformity') > 0.55 && f('eggColorFrac') > 0.25 && pred.confidence < 0.75) {
      return { label: 'eggs', confidence: Math.max(0.55, pred.proba[ei] + 0.35), helper: 'egg-tray', raw: pred.proba[ei], features: x };
    }
    return { ...pred, features: x };
  }

  /**
   * @param {{width:number,height:number,data:Uint8ClampedArray}} photo RGBA
   * @param {(stage:string, progress:number)=>void} [onProgress]
   */
  /** @param {{allowed?: Iterable<string>}} [opts] restrict answers to these items (the shopping list) */
  async detect(photo, onProgress = () => {}, opts = {}) {
    const analysis = await this.analyze(photo, onProgress);
    onProgress('count', 0.9);
    await tick();
    const detections = this.decide(analysis, photo, opts);
    onProgress('done', 1);
    return {
      detections,
      proposals: analysis.boxes.length,
      clusters: analysis.k,
      ms: Math.round(performance.now() - analysis.t0),
      segmentation: { labels: analysis.labels, width: analysis.img.width, height: analysis.img.height },
      analysis, // kept so the app can re-decide instantly after a correction
    };
  }

  /** Slow part: K-Means proposals + features for every region (independent of thresholds). */
  async analyze(photo, onProgress = () => {}) {
    const t0 = performance.now();
    const { img, scale } = downscale(photo);
    onProgress('segment', 0.1);
    await tick();
    const { boxes: raw, labels, k } = proposeRegions(img);
    onProgress('classify', 0.35);
    await tick();
    const boxes = [], feats = [], feats2 = this.tta ? [] : null;
    for (let i = 0; i < raw.length; i++) {
      const box = pad(raw[i], img.width, img.height);
      boxes.push(box);
      feats.push(this.features(img, box));
      if (feats2) feats2.push(this.features(img, pad(raw[i], img.width, img.height, -0.06)));
      if (i % 12 === 0) {
        onProgress('classify', 0.35 + 0.5 * (i / raw.length));
        await tick();
      }
    }
    return { img, scale, boxes, feats, feats2, labels, k, t0 };
  }

  /** Fast part: Decision Tree + helpers + filtering + non-max suppression + egg counting. */
  decide({ boxes, feats, feats2, scale, img }, photo, { allowed } = {}) {
    const allow = allowed ? new Set(allowed) : null;
    const dets = [];
    // per-feature spread across this photo's regions: the yardstick for "similar to a taught example"
    let scaleVec = null;
    if (this.personal && feats.length) {
      const m = feats[0].length;
      scaleVec = new Array(m).fill(0);
      const mean = new Array(m).fill(0);
      for (const f of feats) for (let j = 0; j < m; j++) mean[j] += f[j] / feats.length;
      for (const f of feats) for (let j = 0; j < m; j++) scaleVec[j] += (f[j] - mean[j]) ** 2 / feats.length;
      scaleVec = scaleVec.map((v) => Math.max(Math.sqrt(v), 1e-3));
    }
    for (let i = 0; i < boxes.length; i++) {
      const b = boxes[i];
      const mine = scaleVec ? this.personalAnswer(feats[i], scaleVec) : null;
      if (mine) {
        // the parent taught this: their answer wins (background = suppress this region)
        // (shown even when the item is not on the shopping list: the parent taught it on purpose)
        if (mine.label !== BACKGROUND) dets.push({ ...mine, box: b, idx: i });
        continue;
      }
      // tall thin strips covering much of the photo are fridge doors / walls, never one item
      if (img && b.h > img.height * 0.4 && b.h > b.w * 2) continue;
      // in a busy photo (a whole fridge) no single item fills a quarter of the frame
      if (img && boxes.length >= 90 && b.w * b.h > img.width * img.height * 0.25) continue;
      const p = this.classifyFeatures(feats[i], allow, this.tta && feats2 ? feats2[i] : null);
      if (p.label !== BACKGROUND && p.confidence >= this.minConfidence) dets.push({ ...p, box: boxes[i], idx: i });
    }
    // a box that holds the centres of 2+ smaller detections is a group, not an item
    const center = (b) => [b.x + b.w / 2, b.y + b.h / 2];
    const singles = dets.filter((d) => {
      const inside = dets.filter((o) => {
        if (o === d || o.box.w * o.box.h > d.box.w * d.box.h * 0.6) return false;
        const [cx, cy] = center(o.box);
        return cx > d.box.x && cx < d.box.x + d.box.w && cy > d.box.y && cy < d.box.y + d.box.h;
      });
      return inside.length < 2;
    });
    // non-max suppression: highest confidence wins, overlapping boxes removed
    singles.sort((a, b) => b.confidence - a.confidence);
    const kept = [];
    for (const d of singles) {
      const clash = kept.some((q) => {
        const o = iou(q.box, d.box);
        return o > 0.3 || (q.label === d.label && o > 0.12) || contains(q.box, d.box) || (contains(d.box, q.box) && q.label === d.label);
      });
      if (!clash) kept.push(d);
    }
    // count eggs inside every egg box at higher resolution (on the full photo)
    const inv = 1 / scale;
    return kept.map((d) => {
      const fullBox = { x: d.box.x * inv, y: d.box.y * inv, w: d.box.w * inv, h: d.box.h * inv };
      const out = { label: d.label, confidence: +d.confidence.toFixed(3), box: fullBox, helper: d.helper || null, idx: d.idx, count: 1, sure: (d.helper ? d.raw : d.confidence) >= this.sureConfidence }; // a helper's guess alone is never "sure"
      if (d.label === 'eggs') out.count = Math.max(1, countEggs(photo, fullBox));
      return out;
    });
  }
}

function contains(a, b) {
  return b.x >= a.x - 2 && b.y >= a.y - 2 && b.x + b.w <= a.x + a.w + 2 && b.y + b.h <= a.y + a.h + 2 && b.w * b.h < a.w * a.h * 0.7;
}

const tick = () => new Promise((r) => (typeof requestAnimationFrame === 'function' ? requestAnimationFrame(() => r()) : setTimeout(r, 0)));

/** Summarise detections into {id -> count} */
export function summarise(detections) {
  const out = {};
  for (const d of detections) out[d.label] = (out[d.label] || 0) + (d.count || 1);
  return out;
}
