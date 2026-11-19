// Random Forest: many CART Decision Trees that vote.
// Each tree is grown on a bootstrap resample of the training rows and may only
// look at a random subset of features at every split, so the trees make
// different mistakes; averaging their leaf probabilities cancels much of it out.

import { DecisionTree } from './decisionTree.js';
import { mulberry32 } from './color.js';

export class RandomForest {
  constructor({ nTrees = 30, maxFeatures = 0, maxDepth = 22, minSamplesLeaf = 2, classes = [], featureNames = [], seed = 1, balanced = false, backgroundShare = 2 } = {}) {
    Object.assign(this, { nTrees, maxFeatures, maxDepth, minSamplesLeaf, classes, featureNames, seed, balanced, backgroundShare });
    this.trees = [];
    this.importance = [];
  }

  /**
   * @param {number[][]} X
   * @param {string[]} y
   * @param {(done:number,total:number)=>void} [onTree] progress callback
   */
  fit(X, y, onTree = () => {}) {
    if (!this.classes.length) this.classes = [...new Set(y)].sort();
    const n = X.length;
    const mtry = this.maxFeatures || Math.max(1, Math.round(Math.sqrt(X[0].length)));
    const rand = mulberry32(this.seed);
    this.trees = [];
    const imp = new Array(X[0].length).fill(0);
    const byClass = this.classes.map(() => []);
    y.forEach((label, i) => byClass[this.classes.indexOf(label)]?.push(i));
    for (let t = 0; t < this.nTrees; t++) {
      let sample;
      if (this.balanced) {
        // balanced bootstrap: about the same number of rows from every class, so rare
        // items (bananas, lettuce) are not drowned out by the big "background" class
        const shares = byClass.map((rows, k) => (rows.length ? (this.classes[k] === 'background' ? this.backgroundShare : 1) : 0));
        const totalShare = shares.reduce((a, b) => a + b, 0);
        const parts = [];
        byClass.forEach((rows, k) => {
          const m = Math.round((n * shares[k]) / totalShare);
          for (let i = 0; i < m; i++) parts.push(rows[Math.floor(rand() * rows.length)]);
        });
        sample = Int32Array.from(parts);
      } else {
        // bootstrap: n rows drawn with replacement
        sample = new Int32Array(n);
        for (let i = 0; i < n; i++) sample[i] = Math.floor(rand() * n);
      }
      const tree = new DecisionTree({
        maxDepth: this.maxDepth,
        minSamplesLeaf: this.minSamplesLeaf,
        minSamplesSplit: this.minSamplesLeaf * 2,
        maxFeatures: mtry,
        seed: this.seed * 1000 + t,
        classes: this.classes,
        featureNames: this.featureNames,
      }).fit(X, y, sample);
      tree.importance.forEach((v, i) => (imp[i] += v / this.nTrees));
      this.trees.push(tree);
      onTree(t + 1, this.nTrees);
    }
    this.importance = imp;
    this.maxFeatures = mtry;
    return this;
  }

  /** Average of every tree's (smoothed) leaf probabilities. */
  predictProba(x, alpha = 0.05) {
    const K = this.classes.length;
    const p = new Array(K).fill(0);
    for (const t of this.trees) {
      const q = t.predictProba(x, alpha);
      for (let i = 0; i < K; i++) p[i] += q[i];
    }
    return p.map((v) => v / this.trees.length);
  }

  predict(x, alpha) {
    const p = this.predictProba(x, alpha);
    let best = 0;
    for (let i = 1; i < p.length; i++) if (p[i] > p[best]) best = i;
    return { label: this.classes[best], confidence: p[best], proba: p };
  }

  depth() {
    return Math.max(...this.trees.map((t) => t.depth()));
  }

  leaves() {
    return this.trees.reduce((a, t) => a + t.leaves(), 0);
  }

  toJSON() {
    // leaves are stored sparsely ([classIndex, count, ...]) to keep the file small
    const pack = (node) => (node.c ? { s: node.c.flatMap((v, i) => (v ? [i, v] : [])) } : { f: node.f, t: node.t, l: pack(node.l), r: pack(node.r) });
    return {
      type: 'random-forest',
      classes: this.classes,
      featureNames: this.featureNames,
      importance: this.importance.map((v) => +v.toFixed(4)),
      params: { nTrees: this.nTrees, maxFeatures: this.maxFeatures, maxDepth: this.maxDepth, minSamplesLeaf: this.minSamplesLeaf, balanced: this.balanced },
      trees: this.trees.map((t) => pack(t.root)),
    };
  }

  static fromJSON(json) {
    const K = json.classes.length;
    const unpack = (node) => {
      if (node.s) {
        const c = new Array(K).fill(0);
        for (let i = 0; i < node.s.length; i += 2) c[node.s[i]] = node.s[i + 1];
        return { c };
      }
      return { f: node.f, t: node.t, l: unpack(node.l), r: unpack(node.r) };
    };
    const f = new RandomForest({ ...json.params, classes: json.classes, featureNames: json.featureNames });
    f.importance = json.importance || [];
    f.trees = json.trees.map((root) => {
      const t = new DecisionTree({ classes: json.classes, featureNames: json.featureNames });
      t.root = unpack(root);
      return t;
    });
    return f;
  }
}

/** Load either model type from its JSON. */
export function loadModel(json) {
  return json.type === 'random-forest' ? RandomForest.fromJSON(json) : DecisionTree.fromJSON(json);
}
