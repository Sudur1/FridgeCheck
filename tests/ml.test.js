import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { kmeans } from '../public/js/ml/kmeans.js';
import { DecisionTree } from '../public/js/ml/decisionTree.js';
import { apriori, recommend } from '../public/js/ml/apriori.js';
import { extractFeatures, FEATURE_NAMES, countEggs } from '../public/js/ml/features.js';
import { itemCrop, composeFridge, createImage, PAINTERS } from '../public/js/ml/synth.js';
import { FridgeDetector, iou } from '../public/js/ml/detector.js';
import { normalizeItem } from '../public/js/ml/labels.js';

test('K-Means separates three obvious clusters', () => {
  const pts = [];
  for (const [cx, cy] of [[0, 0], [10, 10], [20, 0]]) for (let i = 0; i < 30; i++) pts.push([cx + Math.sin(i) * 0.5, cy + Math.cos(i) * 0.5]);
  const { labels, centroids } = kmeans(pts, 3);
  assert.equal(centroids.length, 3);
  for (let g = 0; g < 3; g++) {
    const group = new Set(labels.slice(g * 30, g * 30 + 30));
    assert.equal(group.size, 1, 'each blob is a single cluster');
  }
});

test('Decision Tree learns a simple rule and round-trips through JSON', () => {
  const X = [], y = [];
  for (let i = 0; i < 200; i++) {
    const a = (i * 37) % 100, b = (i * 11) % 100;
    X.push([a, b]);
    y.push(a > 50 ? (b > 30 ? 'A' : 'B') : 'C');
  }
  const t = new DecisionTree({ maxDepth: 5 }).fit(X, y);
  assert.equal(t.predict([80, 80]).label, 'A');
  assert.equal(t.predict([80, 10]).label, 'B');
  assert.equal(t.predict([10, 90]).label, 'C');
  const t2 = DecisionTree.fromJSON(JSON.parse(JSON.stringify(t.toJSON())));
  assert.equal(t2.predict([80, 10]).label, 'B');
});

test('Apriori finds bread ⇒ butter and recommends it', () => {
  const tx = [];
  for (let i = 0; i < 100; i++) tx.push(i % 10 < 8 ? ['bread', 'butter', i % 2 ? 'milk' : 'eggs'] : ['apple', 'milk']);
  const { rules } = apriori(tx, { minSupport: 0.1, minConfidence: 0.5 });
  const r = rules.find((r) => r.if.join() === 'bread' && r.then === 'butter');
  assert.ok(r, 'rule exists');
  assert.equal(r.confidence, 1);
  const rec = recommend(['bread'], rules);
  assert.equal(rec[0].item, 'butter');
});

test('feature vector has the documented length and is finite', () => {
  const img = itemCrop('milk', 1);
  const f = extractFeatures(img);
  assert.equal(f.length, FEATURE_NAMES.length);
  assert.ok(f.every(Number.isFinite));
});

test('egg counter counts eggs on a painted tray', () => {
  const img = createImage(240, 120, [235, 238, 240]);
  // deterministic open tray: 2 rows x 4 eggs
  PAINTERS.eggs.paint(img, 10, 10, 220, 100, (() => { let s = 0; const seq = [0.1, 0.5, 0.95, 0.5]; return () => seq[s++ % seq.length]; })());
  const n = countEggs(img, { x: 0, y: 0, w: 240, h: 120 });
  assert.ok(n >= 4, `expected several eggs, got ${n}`);
});

test('shopping list text maps to catalog items', () => {
  assert.equal(normalizeItem('A dozen eggs'), 'eggs');
  assert.equal(normalizeItem('Organic whole milk'), 'milk');
  assert.equal(normalizeItem('yoghurt'), 'yogurt');
  assert.equal(normalizeItem('Strawberries'), 'strawberry');
  assert.equal(normalizeItem('dragon fruit'), 'dragon-fruit');
});

test('trained detector finds items in a generated fridge', { skip: !existsSync('public/models/tree.json') && 'run npm run train first' }, async () => {
  const det = new FridgeDetector(JSON.parse(readFileSync('public/models/tree.json', 'utf8')));
  let hits = 0, total = 0;
  for (const seed of [5, 6, 7]) {
    const { img, truth } = composeFridge(990000 + seed, { width: 540, height: 720 });
    const { detections } = await det.detect(img);
    for (const t of truth) {
      total++;
      if (detections.some((d) => d.label === t.id && iou(d.box, t.box) > 0.3)) hits++;
    }
  }
  const recall = hits / total;
  console.log(`    scene recall: ${(recall * 100).toFixed(0)}% (${hits}/${total})`);
  assert.ok(recall > 0.3, `recall too low: ${recall}`);
});

test('Random Forest learns, votes and round-trips through compact JSON', async () => {
  const { RandomForest, loadModel } = await import('../public/js/ml/randomForest.js');
  const X = [], y = [];
  for (let i = 0; i < 300; i++) {
    const a = (i * 37) % 100, b = (i * 11) % 100, c = (i * 7) % 13;
    X.push([a, b, c]);
    y.push(a > 50 ? (b > 30 ? 'A' : 'B') : 'C');
  }
  const f = new RandomForest({ nTrees: 15, maxDepth: 8 }).fit(X, y);
  assert.equal(f.predict([80, 80, 1]).label, 'A');
  assert.equal(f.predict([10, 90, 1]).label, 'C');
  const f2 = loadModel(JSON.parse(JSON.stringify(f.toJSON())));
  assert.equal(f2.trees.length, 15);
  assert.equal(f2.predict([80, 10, 1]).label, f.predict([80, 10, 1]).label);
});

test('personal corrections: a taught region is recognised, unrelated regions are left alone', { skip: !existsSync('public/models/tree.json') && 'run npm run train first' }, async () => {
  const tree = JSON.parse(readFileSync('public/models/tree.json', 'utf8'));
  const det = new FridgeDetector(tree, { minConfidence: 0.99, sureConfidence: 0.45 }); // forest alone reports nothing
  const scene = composeFridge(11);
  const image = scene.image || scene.img || scene;
  const a = await det.analyze(image);
  // teach: region 0 is a banana (whatever the forest thought)
  det.setPersonal([{ x: a.feats[0], label: 'banana' }]);
  const dets = det.decide(a, image, {});
  const mine = dets.filter((d) => d.helper === 'you');
  assert.ok(mine.some((d) => d.idx === 0 && d.label === 'banana' && d.sure), 'taught region comes back as a sure banana');
  assert.ok(mine.length < a.boxes.length / 3, `one example must not take over the photo (${mine.length}/${a.boxes.length})`);
  // forgetting restores the original behaviour
  det.setPersonal([]);
  assert.equal(det.decide(a, image, {}).filter((d) => d.helper === 'you').length, 0);
});
