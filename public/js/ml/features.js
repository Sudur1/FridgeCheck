// Hand-crafted visual features for one region of a photo.
// The same code runs at training time (Node) and in the browser, so the
// Decision Tree always sees features computed exactly the same way.
//
// Special care for the hard cases parents care about:
//   • Egg trays  -> K-Means splits the crop into colours, then we count
//                   egg-shaped blobs of an egg-coloured cluster.
//   • Milk cartons / jugs -> rectangularity, tall aspect, "whiteness",
//                   coloured top band / cap and vertical-edge strength.

import { rgbToLab, cropResize } from './color.js';
import { kmeans } from './kmeans.js';

export const PATCH = 56;

export const FEATURE_NAMES = [
  'meanL', 'meanA', 'meanB', 'stdL', 'stdA', 'stdB', 'meanChroma',
  'hue0', 'hue1', 'hue2', 'hue3', 'hue4', 'hue5', 'hue6', 'hue7',
  'whiteFrac', 'darkFrac', 'greyFrac', 'satFrac',
  'dom1L', 'dom1A', 'dom1B', 'dom1Share', 'dom2L', 'dom2A', 'dom2B', 'dom2Share',
  'edgeMean', 'vertEdgeRatio', 'strongEdgeFrac', 'laplacian',
  'fgFill', 'fgRectangularity', 'fgEllipseFit', 'fgAspect', 'fgCenterY',
  'boxAspect', 'topBandDelta', 'capDelta', 'lrSymmetry',
  'eggBlobs', 'eggUniformity', 'eggColorFrac', 'roundBlobs', 'cartonScore',
  // finer colour: 16 hue bins (weighted by colourfulness)
  ...Array.from({ length: 16 }, (_, i) => `hue16_${i}`),
  // HOG-lite: 8 edge directions in each of 4 quadrants (outline shape)
  ...Array.from({ length: 32 }, (_, i) => `hog_q${i >> 3}_${i & 7}`),
  // LBP: uniform local binary patterns (surface texture)
  ...Array.from({ length: 10 }, (_, i) => `lbp${i}`),
];

const S = PATCH;

// ---------------------------------------------------------------- bag of visual words
// Every crop is cut into a 7x7 grid of 8x8-pixel cells. Each cell becomes a small
// "local descriptor" (its colour + which way its edges point). K-Means groups
// thousands of these descriptors from the training photos into BOW_K "visual words"
// (e.g. "white smooth", "yellow curved edge", "red with highlights"). A region is
// then described by how often each word appears in it — in the whole crop and in
// its top and bottom half — which captures texture and parts far better than averages.
export const DESC_CELL = 8;
export const DESC_GRID = S / DESC_CELL; // 7
export const DESC_DIM = 13;
export const BOW_K = 64;
export const BOW_NAMES = [
  ...Array.from({ length: BOW_K }, (_, i) => `bow${i}`),
  ...Array.from({ length: BOW_K }, (_, i) => `bowTop${i}`),
  ...Array.from({ length: BOW_K }, (_, i) => `bowBot${i}`),
];

/** Bag-of-visual-words histogram (global, top half, bottom half) for one crop's descriptors. */
export function encodeBow(desc, codebook) {
  const K = codebook.length, cells = desc.length / DESC_DIM;
  const out = new Array(K * 3).fill(0);
  let nTop = 0, nBot = 0;
  for (let c = 0; c < cells; c++) {
    let best = 0, bestD = Infinity;
    for (let k = 0; k < K; k++) {
      const ck = codebook[k];
      let d = 0;
      for (let j = 0; j < DESC_DIM; j++) { const t = desc[c * DESC_DIM + j] - ck[j]; d += t * t; if (d >= bestD) break; }
      if (d < bestD) { bestD = d; best = k; }
    }
    const row = Math.floor(c / DESC_GRID);
    out[best]++;
    if (row < DESC_GRID / 2 - 0.5) { out[K + best]++; nTop++; } else if (row > DESC_GRID / 2 - 0.5) { out[2 * K + best]++; nBot++; }
  }
  for (let k = 0; k < K; k++) {
    out[k] = +(out[k] / cells).toFixed(4);
    out[K + k] = +(out[K + k] / (nTop || 1)).toFixed(4);
    out[2 * K + k] = +(out[2 * K + k] / (nBot || 1)).toFixed(4);
  }
  return out;
}

function labOf(patch) {
  const n = patch.width * patch.height;
  const L = new Float32Array(n), A = new Float32Array(n), B = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const [l, a, b] = rgbToLab(patch.data[i * 4], patch.data[i * 4 + 1], patch.data[i * 4 + 2]);
    L[i] = l; A[i] = a; B[i] = b;
  }
  return { L, A, B };
}

const median = (arr) => {
  const s = Float32Array.from(arr).sort();
  return s[s.length >> 1] || 0;
};

/** 4-connected components of a binary mask. Returns blob stats. */
export function components(mask, w, h, minArea = 1) {
  const seen = new Uint8Array(w * h);
  const stack = new Int32Array(w * h);
  const blobs = [];
  for (let start = 0; start < w * h; start++) {
    if (!mask[start] || seen[start]) continue;
    let top = 0, area = 0, x0 = w, y0 = h, x1 = 0, y1 = 0, sx = 0, sy = 0;
    stack[top++] = start;
    seen[start] = 1;
    while (top) {
      const p = stack[--top];
      const x = p % w, y = (p / w) | 0;
      area++; sx += x; sy += y;
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
      const nb = [x > 0 ? p - 1 : -1, x < w - 1 ? p + 1 : -1, y > 0 ? p - w : -1, y < h - 1 ? p + w : -1];
      for (const q of nb) if (q >= 0 && mask[q] && !seen[q]) { seen[q] = 1; stack[top++] = q; }
    }
    if (area >= minArea) blobs.push({ area, x: x0, y: y0, w: x1 - x0 + 1, h: y1 - y0 + 1, cx: sx / area, cy: sy / area });
  }
  return blobs;
}

function erode(mask, w, h) {
  const out = new Uint8Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      out[i] = mask[i] && mask[i - 1] && mask[i + 1] && mask[i - w] && mask[i + w] ? 1 : 0;
    }
  }
  return out;
}

const isEggColor = (L, a, b) => {
  const C = Math.hypot(a, b);
  // white eggs: bright and nearly neutral. brown eggs: mid-bright, warm (a,b > 0)
  return (L > 68 && C < 22 && b > -6) || (L > 42 && L < 85 && a > 3 && a < 26 && b > 12 && b < 42);
};

/**
 * Count egg-shaped blobs. K-Means separates eggs from the tray/carton colour,
 * erosion splits touching eggs, then blobs are filtered by size and roundness.
 * @returns {{count:number, uniformity:number, blobs:object[]}}
 */
export function eggBlobs(lab, w, h, seed = 3) {
  const n = w * h;
  const pts = new Array(n);
  for (let i = 0; i < n; i++) pts[i] = [lab.L[i], lab.A[i] * 1.4, lab.B[i] * 1.4];
  const km = kmeans(pts, 3, { maxIter: 12, seed });
  let best = { count: 0, uniformity: 0, blobs: [] };
  km.centroids.forEach((c, k) => {
    if (!isEggColor(c[0], c[1] / 1.4, c[2] / 1.4)) return;
    let mask = new Uint8Array(n);
    for (let i = 0; i < n; i++) mask[i] = km.labels[i] === k ? 1 : 0;
    mask = erode(mask, w, h);
    const minA = n * 0.004, maxA = n * 0.14;
    const blobs = components(mask, w, h, 2).filter((b) => {
      const asp = b.h / b.w;
      const fill = b.area / (b.w * b.h);
      return b.area >= minA && b.area <= maxA && asp > 0.5 && asp < 2 && fill > 0.5;
    });
    if (blobs.length < 2) return;
    const areas = blobs.map((b) => b.area);
    const mean = areas.reduce((a, b) => a + b, 0) / areas.length;
    const sd = Math.sqrt(areas.reduce((a, b) => a + (b - mean) ** 2, 0) / areas.length);
    const uniformity = Math.max(0, 1 - sd / mean);
    // keep only blobs similar in size to the median (eggs are all about the same size)
    const med = median(areas);
    const similar = blobs.filter((b) => b.area > med * 0.4 && b.area < med * 2.2);
    if (similar.length * (0.5 + uniformity) > best.count * (0.5 + best.uniformity)) {
      best = { count: similar.length, uniformity, blobs: similar };
    }
  });
  return best;
}

/**
 * Count eggs inside a region of the full image at a higher resolution.
 */
export function countEggs(img, box) {
  const side = 96;
  const ar = box.h / box.w;
  const w = ar > 1 ? Math.round(side / ar) : side;
  const h = ar > 1 ? side : Math.round(side * ar);
  const patch = cropResize(img, box, Math.max(8, w), Math.max(8, h));
  return eggBlobs(labOf(patch), patch.width, patch.height).count;
}

/**
 * @param {{width:number,height:number,data:Uint8ClampedArray}} img full image (RGBA)
 * @param {{x:number,y:number,w:number,h:number}} [box] region, default whole image
 * @returns {number[]} feature vector aligned with FEATURE_NAMES
 */
/**
 * @param {{withDesc?: boolean}} [opts] withDesc: also attach the raw local descriptors
 *   (Uint8Array, 49 cells x 13 values) as `.desc` for the bag-of-visual-words step
 */
export function extractFeatures(img, box = { x: 0, y: 0, w: img.width, h: img.height }, opts = {}) {
  const patch = cropResize(img, box, S, S);
  const lab = labOf(patch);
  const { L, A, B } = lab;
  const n = S * S;

  // --- colour statistics
  let mL = 0, mA = 0, mB = 0, mC = 0;
  for (let i = 0; i < n; i++) { mL += L[i]; mA += A[i]; mB += B[i]; mC += Math.hypot(A[i], B[i]); }
  mL /= n; mA /= n; mB /= n; mC /= n;
  let vL = 0, vA = 0, vB = 0;
  for (let i = 0; i < n; i++) { vL += (L[i] - mL) ** 2; vA += (A[i] - mA) ** 2; vB += (B[i] - mB) ** 2; }
  const hue = new Array(8).fill(0);
  const hue16 = new Array(16).fill(0);
  let white = 0, dark = 0, grey = 0, sat = 0, eggCol = 0;
  for (let i = 0; i < n; i++) {
    const C = Math.hypot(A[i], B[i]);
    if (C > 12) {
      const ang16 = ((Math.atan2(B[i], A[i]) * 180) / Math.PI + 360) % 360;
      hue16[Math.floor(ang16 / 22.5)] += Math.min(1, C / 40);
    }
    if (C > 15) {
      const ang = (Math.atan2(B[i], A[i]) * 180) / Math.PI + 360;
      hue[Math.floor((ang % 360) / 45)]++;
    }
    if (L[i] > 78 && C < 14) white++;
    else if (L[i] < 25) dark++;
    else if (C < 10) grey++;
    if (C > 30) sat++;
    if (isEggColor(L[i], A[i], B[i])) eggCol++;
  }

  // --- dominant colours with K-Means (k = 3)
  const pts = new Array(n);
  for (let i = 0; i < n; i++) pts[i] = [L[i], A[i], B[i]];
  const km = kmeans(pts, 3, { maxIter: 10, seed: 11 });
  const order = km.sizes.map((s, i) => i).sort((a, b) => km.sizes[b] - km.sizes[a]);
  const d1 = km.centroids[order[0]] || [mL, mA, mB];
  const d2 = km.centroids[order[1]] || d1;

  // --- edges (Sobel on L)
  let gxSum = 0, gySum = 0, eSum = 0, strong = 0, lap = 0;
  const hog = new Array(32).fill(0);
  const lbp = new Array(10).fill(0);
  const gMag = new Float32Array(n), gBin = new Uint8Array(n);
  for (let y = 1; y < S - 1; y++) {
    for (let x = 1; x < S - 1; x++) {
      const i = y * S + x;
      const gx = L[i - S + 1] + 2 * L[i + 1] + L[i + S + 1] - L[i - S - 1] - 2 * L[i - 1] - L[i + S - 1];
      const gy = L[i + S - 1] + 2 * L[i + S] + L[i + S + 1] - L[i - S - 1] - 2 * L[i - S] - L[i - S + 1];
      const m = Math.hypot(gx, gy);
      gxSum += Math.abs(gx); gySum += Math.abs(gy); eSum += m;
      gMag[i] = m;
      gBin[i] = Math.min(7, Math.floor((((Math.atan2(gy, gx) + Math.PI) % Math.PI) / Math.PI) * 8));
      if (m > 4) {
        const q = (y < S / 2 ? 0 : 2) + (x < S / 2 ? 0 : 1);
        const ang = (Math.atan2(gy, gx) + Math.PI) % Math.PI; // unsigned direction 0..PI
        hog[q * 8 + Math.min(7, Math.floor((ang / Math.PI) * 8))] += m;
      }
      // LBP: compare the 8 neighbours with the centre, count 0->1 transitions
      const nb = [i - S - 1, i - S, i - S + 1, i + 1, i + S + 1, i + S, i + S - 1, i - 1];
      let ones = 0, trans = 0, prev = L[nb[7]] >= L[i] + 2 ? 1 : 0;
      for (const q2 of nb) { const bit = L[q2] >= L[i] + 2 ? 1 : 0; ones += bit; trans += bit !== prev ? 1 : 0; prev = bit; }
      lbp[trans <= 2 ? ones : 9]++;
      if (m > 60) strong++;
      lap += Math.abs(4 * L[i] - L[i - 1] - L[i + 1] - L[i - S] - L[i + S]);
    }
  }
  const inner = (S - 2) * (S - 2);

  // --- foreground vs. background (background colour = median of the border)
  const border = [[], [], []];
  for (let i = 0; i < S; i++) {
    for (const p of [i, (S - 1) * S + i, i * S, i * S + S - 1]) {
      border[0].push(L[p]); border[1].push(A[p]); border[2].push(B[p]);
    }
  }
  const bg = border.map(median);
  const fg = new Uint8Array(n);
  let fx0 = S, fy0 = S, fx1 = 0, fy1 = 0, fgCount = 0, fySum = 0;
  for (let i = 0; i < n; i++) {
    const dE = Math.hypot(L[i] - bg[0], A[i] - bg[1], B[i] - bg[2]);
    if (dE > 16) {
      fg[i] = 1; fgCount++;
      const x = i % S, y = (i / S) | 0;
      fySum += y;
      if (x < fx0) fx0 = x; if (x > fx1) fx1 = x; if (y < fy0) fy0 = y; if (y > fy1) fy1 = y;
    }
  }
  const fgW = fgCount ? fx1 - fx0 + 1 : S, fgH = fgCount ? fy1 - fy0 + 1 : S;
  const fgBoxArea = fgW * fgH;
  const rect = fgCount ? fgCount / fgBoxArea : 0;
  const ellipseFit = fgCount ? Math.min(1.5, fgCount / ((Math.PI / 4) * fgBoxArea)) : 0;

  // --- top band / cap (milk cartons, bottles, yogurt lids)
  const rowMean = (y0, y1) => {
    let l = 0, a = 0, b = 0, c = 0;
    for (let y = Math.max(0, y0); y < Math.min(S, y1); y++) {
      for (let x = fx0; x <= Math.min(S - 1, fx1); x++) { const i = y * S + x; l += L[i]; a += A[i]; b += B[i]; c++; }
    }
    return c ? [l / c, a / c, b / c] : [mL, mA, mB];
  };
  const top = rowMean(fy0, fy0 + Math.max(1, Math.round(fgH * 0.18)));
  const mid = rowMean(fy0 + Math.round(fgH * 0.35), fy0 + Math.round(fgH * 0.75));
  const cap = rowMean(fy0, fy0 + Math.max(1, Math.round(fgH * 0.08)));
  const topBandDelta = Math.hypot(top[0] - mid[0], top[1] - mid[1], top[2] - mid[2]);
  const capDelta = Math.hypot(cap[0] - mid[0], cap[1] - mid[1], cap[2] - mid[2]);

  let sym = 0;
  for (let y = 0; y < S; y++) for (let x = 0; x < S / 2; x++) sym += Math.abs(L[y * S + x] - L[y * S + S - 1 - x]);
  sym /= n / 2;

  // --- eggs: K-Means + blob counting
  const eggs = eggBlobs(lab, S, S);

  // --- generic round blobs inside the foreground (fruit piles, grapes)
  const roundBlobs = components(erode(fg, S, S), S, S, 6).filter((b) => {
    const f = b.area / (b.w * b.h);
    const asp = b.h / b.w;
    return f > 0.62 && f < 0.9 && asp > 0.7 && asp < 1.45;
  }).length;

  const boxAspect = Math.log(box.h / Math.max(1, box.w));
  const fgAspect = Math.log(fgH / Math.max(1, fgW));
  const whiteFrac = white / n;
  // heuristic carton evidence the tree can split on (tall, boxy, mostly white, coloured band)
  const cartonScore =
    Math.max(0, Math.min(1, (fgAspect - 0.25) / 0.6)) * 0.35 +
    Math.max(0, Math.min(1, (rect - 0.7) / 0.25)) * 0.25 +
    Math.min(1, whiteFrac * 1.6) * 0.25 +
    Math.min(1, topBandDelta / 40) * 0.15;

  const feats = [
    mL, mA, mB, Math.sqrt(vL / n), Math.sqrt(vA / n), Math.sqrt(vB / n), mC,
    ...hue.map((h) => h / n),
    whiteFrac, dark / n, grey / n, sat / n,
    d1[0], d1[1], d1[2], km.sizes[order[0]] / n, d2[0], d2[1], d2[2], (km.sizes[order[1]] || 0) / n,
    eSum / inner, gxSum / (gxSum + gySum + 1e-6), strong / inner, lap / inner,
    fgCount / n, rect, ellipseFit, fgAspect, fgCount ? fySum / fgCount / S : 0.5,
    boxAspect, topBandDelta, capDelta, sym,
    eggs.count, eggs.uniformity, eggCol / n, roundBlobs, cartonScore,
    ...hue16.map((h) => h / n),
    ...hog.map((v, i) => v / (hog.slice(i & ~7, (i & ~7) + 8).reduce((a, b) => a + b, 0) || 1)),
    ...lbp.map((v) => v / inner),
  ].map((v) => (Number.isFinite(v) ? +v.toFixed(4) : 0));
  if (opts.withDesc) feats.desc = localDescriptors(L, A, B, gMag, gBin);
  return feats;
}

/** 13 numbers per 8x8 cell: mean L,a,b, L contrast, edge strength, 8 edge directions. Scaled to 0..255. */
function localDescriptors(L, A, B, gMag, gBin) {
  const out = new Uint8Array(DESC_GRID * DESC_GRID * DESC_DIM);
  const q = (v) => Math.max(0, Math.min(255, Math.round(v * 255)));
  let o = 0;
  for (let cy = 0; cy < DESC_GRID; cy++) {
    for (let cx = 0; cx < DESC_GRID; cx++) {
      let l = 0, a = 0, b = 0, l2 = 0, mag = 0;
      const ori = new Array(8).fill(0);
      for (let y = cy * DESC_CELL; y < (cy + 1) * DESC_CELL; y++) {
        for (let x = cx * DESC_CELL; x < (cx + 1) * DESC_CELL; x++) {
          const i = y * S + x;
          l += L[i]; a += A[i]; b += B[i]; l2 += L[i] * L[i];
          mag += gMag[i];
          ori[gBin[i]] += gMag[i];
        }
      }
      const m = DESC_CELL * DESC_CELL;
      l /= m; a /= m; b /= m;
      const sd = Math.sqrt(Math.max(0, l2 / m - l * l));
      const os = ori.reduce((s2, v) => s2 + v, 0) || 1;
      out[o++] = q(l / 100); out[o++] = q((a + 60) / 120); out[o++] = q((b + 60) / 120);
      out[o++] = q(sd / 30); out[o++] = q(mag / m / 120);
      for (const v of ori) out[o++] = q((v / os) * 0.9); // directions weigh a bit less than colour
    }
  }
  return out;
}
