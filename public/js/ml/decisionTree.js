// CART Decision Tree classifier (Gini impurity, numeric features).
// Trained offline with `npm run train`, serialised to JSON and loaded in the browser.
// Also the building block of the Random Forest (randomForest.js): it can be grown on a
// bootstrap sample and look at only a random subset of features at each split.

import { mulberry32 } from './color.js';

/**
 * @typedef {{f:number,t:number,l:Node,r:Node}|{c:number[]}} Node
 *   internal node: feature index f, threshold t (go left if x[f] <= t)
 *   leaf: c = class counts
 */

function gini(counts, total) {
  if (!total) return 0;
  let s = 1;
  for (const c of counts) {
    const p = c / total;
    s -= p * p;
  }
  return s;
}

export class DecisionTree {
  constructor({ maxDepth = 16, minSamplesSplit = 4, minSamplesLeaf = 2, minGain = 1e-4, classes = [], featureNames = [], maxFeatures = 0, seed = 1 } = {}) {
    Object.assign(this, { maxDepth, minSamplesSplit, minSamplesLeaf, minGain, classes, featureNames, maxFeatures, seed });
    this.root = null;
    this.importance = [];
  }

  /**
   * @param {number[][]} X feature rows
   * @param {string[]} y  labels
   * @param {Int32Array} [sampleIdx] rows to train on (may repeat: bootstrap sample)
   */
  fit(X, y, sampleIdx) {
    if (!this.classes.length) this.classes = [...new Set(y)].sort();
    const index = new Map(this.classes.map((c, i) => [c, i]));
    const Y = Int32Array.from(y, (v) => index.get(v));
    const nFeat = X[0].length;
    this.importance = new Array(nFeat).fill(0);
    this._rand = mulberry32(this.seed);
    const idx = sampleIdx || Int32Array.from(X.keys());
    this.root = this._grow(X, Y, idx, 0, nFeat);
    const tot = this.importance.reduce((a, b) => a + b, 0) || 1;
    this.importance = this.importance.map((v) => v / tot);
    return this;
  }

  _leaf(Y, idx) {
    const c = new Array(this.classes.length).fill(0);
    for (const i of idx) c[Y[i]]++;
    return { c };
  }

  _grow(X, Y, idx, depth, nFeat) {
    const K = this.classes.length;
    const n = idx.length;
    const counts = new Array(K).fill(0);
    for (const i of idx) counts[Y[i]]++;
    const parentGini = gini(counts, n);
    if (depth >= this.maxDepth || n < this.minSamplesSplit || parentGini === 0) return { c: counts };

    let best = { gain: this.minGain, f: -1, t: 0 };
    const order = new Int32Array(n);
    // random subset of features at this split (Random Forest); all features for a plain tree
    let feats = Array.from({ length: nFeat }, (_, i) => i);
    if (this.maxFeatures && this.maxFeatures < nFeat) {
      for (let i = 0; i < this.maxFeatures; i++) {
        const j = i + Math.floor(this._rand() * (nFeat - i));
        [feats[i], feats[j]] = [feats[j], feats[i]];
      }
      feats = feats.slice(0, this.maxFeatures);
    }
    for (const f of feats) {
      // sort sample indices by this feature
      for (let i = 0; i < n; i++) order[i] = idx[i];
      order.sort((a, b) => X[a][f] - X[b][f]);
      const left = new Array(K).fill(0);
      const right = counts.slice();
      for (let i = 0; i < n - 1; i++) {
        const yi = Y[order[i]];
        left[yi]++;
        right[yi]--;
        const nl = i + 1, nr = n - nl;
        const a = X[order[i]][f], b = X[order[i + 1]][f];
        if (a === b || nl < this.minSamplesLeaf || nr < this.minSamplesLeaf) continue;
        const g = parentGini - (nl / n) * gini(left, nl) - (nr / n) * gini(right, nr);
        if (g > best.gain) best = { gain: g, f, t: (a + b) / 2 };
      }
    }
    if (best.f < 0) return { c: counts };
    this.importance[best.f] += best.gain * n;
    const L = [], R = [];
    for (const i of idx) (X[i][best.f] <= best.t ? L : R).push(i);
    return {
      f: best.f,
      t: +best.t.toFixed(5),
      l: this._grow(X, Y, Int32Array.from(L), depth + 1, nFeat),
      r: this._grow(X, Y, Int32Array.from(R), depth + 1, nFeat),
    };
  }

  /** Class probabilities for one feature row (Laplace-smoothed leaf counts). */
  /**
   * Class probabilities for one feature row. `alpha` is Laplace smoothing:
   * a bigger alpha makes leaves backed by only a few training examples less confident.
   */
  predictProba(x, alpha = 0.05) {
    let node = this.root;
    while (!node.c) node = x[node.f] <= node.t ? node.l : node.r;
    const total = node.c.reduce((a, b) => a + b, 0);
    const K = node.c.length;
    return node.c.map((v) => (v + alpha) / (total + alpha * K));
  }

  predict(x, alpha) {
    const p = this.predictProba(x, alpha);
    let best = 0;
    for (let i = 1; i < p.length; i++) if (p[i] > p[best]) best = i;
    return { label: this.classes[best], confidence: p[best], proba: p };
  }

  depth(node = this.root) {
    return node.c ? 0 : 1 + Math.max(this.depth(node.l), this.depth(node.r));
  }

  leaves(node = this.root) {
    return node.c ? 1 : this.leaves(node.l) + this.leaves(node.r);
  }

  toJSON() {
    return {
      type: 'cart-decision-tree',
      classes: this.classes,
      featureNames: this.featureNames,
      importance: this.importance.map((v) => +v.toFixed(4)),
      params: { maxDepth: this.maxDepth, minSamplesSplit: this.minSamplesSplit, minSamplesLeaf: this.minSamplesLeaf },
      root: this.root,
    };
  }

  static fromJSON(json) {
    const t = new DecisionTree({ ...json.params, classes: json.classes, featureNames: json.featureNames });
    t.root = json.root;
    t.importance = json.importance || [];
    return t;
  }
}
