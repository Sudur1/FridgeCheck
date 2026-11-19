// K-Means clustering with k-means++ seeding.
// Used to (1) split the fridge photo into colour regions and
// (2) find the dominant colours inside each detected item.

import { mulberry32 } from './color.js';

function dist2(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    s += d * d;
  }
  return s;
}

/**
 * @param {ArrayLike<number>[]} points  vectors of equal length
 * @param {number} k
 * @param {{maxIter?: number, seed?: number, tol?: number}} opts
 * @returns {{centroids: number[][], labels: Int32Array, sizes: number[], inertia: number}}
 */
export function kmeans(points, k, { maxIter = 25, seed = 7, tol = 1e-3 } = {}) {
  const n = points.length;
  if (!n) return { centroids: [], labels: new Int32Array(0), sizes: [], inertia: 0 };
  k = Math.max(1, Math.min(k, n));
  const dim = points[0].length;
  const rand = mulberry32(seed);

  // k-means++ initialisation: spread the starting centres out.
  const centroids = [Array.from(points[Math.floor(rand() * n)])];
  const d2 = new Float64Array(n).fill(Infinity);
  while (centroids.length < k) {
    const last = centroids[centroids.length - 1];
    let total = 0;
    for (let i = 0; i < n; i++) {
      const d = dist2(points[i], last);
      if (d < d2[i]) d2[i] = d;
      total += d2[i];
    }
    if (total === 0) break;
    let r = rand() * total;
    let pick = n - 1;
    for (let i = 0; i < n; i++) {
      r -= d2[i];
      if (r <= 0) { pick = i; break; }
    }
    centroids.push(Array.from(points[pick]));
  }
  k = centroids.length;

  const labels = new Int32Array(n);
  let inertia = 0;
  for (let iter = 0; iter < maxIter; iter++) {
    // assignment step
    inertia = 0;
    for (let i = 0; i < n; i++) {
      let best = 0, bestD = Infinity;
      for (let c = 0; c < k; c++) {
        const d = dist2(points[i], centroids[c]);
        if (d < bestD) { bestD = d; best = c; }
      }
      labels[i] = best;
      inertia += bestD;
    }
    // update step
    const sums = Array.from({ length: k }, () => new Float64Array(dim));
    const counts = new Array(k).fill(0);
    for (let i = 0; i < n; i++) {
      const c = labels[i];
      counts[c]++;
      const p = points[i];
      for (let j = 0; j < dim; j++) sums[c][j] += p[j];
    }
    let shift = 0;
    for (let c = 0; c < k; c++) {
      if (!counts[c]) {
        // re-seed an empty cluster on a random point
        centroids[c] = Array.from(points[Math.floor(rand() * n)]);
        shift += 1;
        continue;
      }
      const next = Array.from(sums[c], (v) => v / counts[c]);
      shift += Math.sqrt(dist2(next, centroids[c]));
      centroids[c] = next;
    }
    if (shift < tol) break;
  }
  const sizes = new Array(k).fill(0);
  for (let i = 0; i < n; i++) sizes[labels[i]]++;
  return { centroids, labels, sizes, inertia };
}

/** Assign new points to the nearest existing centroid. */
export function assign(points, centroids) {
  const labels = new Int32Array(points.length);
  for (let i = 0; i < points.length; i++) {
    let best = 0, bestD = Infinity;
    for (let c = 0; c < centroids.length; c++) {
      const d = dist2(points[i], centroids[c]);
      if (d < bestD) { bestD = d; best = c; }
    }
    labels[i] = best;
  }
  return labels;
}
