// Procedural image generator.
// Paints fridge items (milk cartons, egg trays, fruit, ...) and whole fridge
// scenes with random colours, lighting, sizes and noise. Used to
//   1) bootstrap the training set when real datasets are not downloaded yet,
//   2) add hard examples for egg trays and cartons on top of real data,
//   3) power the "Try a sample fridge" demo button and the automated tests.

import { mulberry32 } from './color.js';

export function createImage(w, h, color = [255, 255, 255]) {
  const data = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    data[i * 4] = color[0]; data[i * 4 + 1] = color[1]; data[i * 4 + 2] = color[2]; data[i * 4 + 3] = 255;
  }
  return { width: w, height: h, data };
}

const clamp = (v) => (v < 0 ? 0 : v > 255 ? 255 : v);

function put(img, x, y, c, alpha = 1, f = 1) {
  if (x < 0 || y < 0 || x >= img.width || y >= img.height) return;
  const i = (y * img.width + x) * 4, d = img.data;
  d[i] = d[i] * (1 - alpha) + clamp(c[0] * f) * alpha;
  d[i + 1] = d[i + 1] * (1 - alpha) + clamp(c[1] * f) * alpha;
  d[i + 2] = d[i + 2] * (1 - alpha) + clamp(c[2] * f) * alpha;
}

/** lighting factor: light from the top-left, `s` = strength */
const light = (u, v, s) => 1 + s * (0.18 - 0.22 * u - 0.3 * v);

export function rect(img, x, y, w, h, c, { alpha = 1, shade = 0.5, r = 0 } = {}) {
  const x0 = Math.round(x), y0 = Math.round(y), x1 = Math.round(x + w), y1 = Math.round(y + h);
  for (let py = y0; py < y1; py++) {
    for (let px = x0; px < x1; px++) {
      if (r) {
        const dx = Math.max(x0 + r - px, 0, px - (x1 - 1 - r));
        const dy = Math.max(y0 + r - py, 0, py - (y1 - 1 - r));
        if (dx * dx + dy * dy > r * r) continue;
      }
      const u = ((px - x0) / Math.max(1, w)) * 2 - 1, v = ((py - y0) / Math.max(1, h)) * 2 - 1;
      put(img, px, py, c, alpha, light(u, v, shade));
    }
  }
}

export function ellipse(img, cx, cy, rx, ry, c, { alpha = 1, shade = 0.7, gloss = 0.25 } = {}) {
  for (let py = Math.floor(cy - ry); py <= Math.ceil(cy + ry); py++) {
    for (let px = Math.floor(cx - rx); px <= Math.ceil(cx + rx); px++) {
      const u = (px - cx) / rx, v = (py - cy) / ry;
      const d = u * u + v * v;
      if (d > 1) continue;
      let f = light(u, v, shade) - 0.18 * shade * d;
      const hl = Math.hypot(u + 0.38, v + 0.42);
      if (hl < 0.35) f += gloss * (1 - hl / 0.35);
      put(img, px, py, c, alpha, f);
    }
  }
}

export function poly(img, pts, c, { alpha = 1, shade = 0.4 } = {}) {
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const x0 = Math.floor(Math.min(...xs)), x1 = Math.ceil(Math.max(...xs));
  const y0 = Math.floor(Math.min(...ys)), y1 = Math.ceil(Math.max(...ys));
  for (let py = y0; py <= y1; py++) {
    for (let px = x0; px <= x1; px++) {
      let inside = false;
      for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
        const [xi, yi] = pts[i], [xj, yj] = pts[j];
        if (yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi) inside = !inside;
      }
      if (!inside) continue;
      const u = ((px - x0) / Math.max(1, x1 - x0)) * 2 - 1, v = ((py - y0) / Math.max(1, y1 - y0)) * 2 - 1;
      put(img, px, py, c, alpha, light(u, v, shade));
    }
  }
}

function jitter(c, amt, rand) {
  const k = 1 + (rand() - 0.5) * amt * 0.6;
  return c.map((v) => clamp(v * k + (rand() - 0.5) * amt * 40));
}
const pick = (arr, rand) => arr[Math.floor(rand() * arr.length)];
const range = (a, b, rand) => a + (b - a) * rand();

// --- item painters -----------------------------------------------------------
// Each painter draws inside the box (x, y, w, h). `aspect` is the typical h/w.

const CAP_COLORS = [[30, 90, 200], [210, 40, 40], [40, 150, 70], [140, 60, 170], [240, 170, 30], [30, 160, 200]];
const WHITE_PACK = [[246, 246, 242], [240, 238, 228], [250, 250, 250], [236, 240, 244]];

export const PAINTERS = {
  milk: {
    aspect: [1.5, 2.6],
    paint(img, x, y, w, h, rand) {
      const band = jitter(pick(CAP_COLORS, rand), 0.4, rand);
      const body = jitter(pick(WHITE_PACK, rand), 0.15, rand);
      if (rand() < 0.6) {
        // gable-top carton
        const roof = h * range(0.14, 0.22, rand);
        rect(img, x, y + roof, w, h - roof, body, { shade: 0.6 });
        poly(img, [[x, y + roof], [x + w * 0.5, y + roof * 0.15], [x + w, y + roof]], jitter(body, 0.1, rand).map((v) => v * 0.92));
        rect(img, x + w * 0.1, y, w * 0.8, roof * 0.25, body.map((v) => v * 0.9));
        const by = y + roof + (h - roof) * range(0.3, 0.55, rand);
        rect(img, x, by, w, (h - roof) * range(0.18, 0.32, rand), band, { shade: 0.5 });
        if (rand() < 0.7) ellipse(img, x + w * 0.62, y + roof * 0.7, w * 0.11, w * 0.09, band, { shade: 0.5 });
      } else {
        // plastic jug with handle and coloured cap
        const capH = h * 0.1;
        rect(img, x + w * 0.35, y, w * 0.3, capH, band, { shade: 0.4, r: 2 });
        rect(img, x + w * 0.22, y + capH * 0.9, w * 0.56, h * 0.16, body, { r: 4, shade: 0.5 });
        rect(img, x, y + h * 0.22, w, h * 0.78, body, { r: Math.min(w, h) * 0.12, shade: 0.7 });
        rect(img, x + w * 0.72, y + h * 0.3, w * 0.16, h * 0.32, body.map((v) => v * 0.78), { r: 3 });
        rect(img, x + w * 0.08, y + h * 0.5, w * 0.6, h * 0.26, band.map((v) => Math.min(255, v + 40)), { shade: 0.3 });
      }
    },
  },
  eggs: {
    aspect: [0.32, 0.85],
    paint(img, x, y, w, h, rand) {
      const trayColors = [[178, 172, 160], [196, 190, 178], [170, 196, 220], [240, 200, 210], [245, 232, 170], [235, 235, 232], [140, 150, 160]];
      const tray = jitter(pick(trayColors, rand), 0.25, rand);
      const brown = rand() < 0.45;
      const eggC = brown ? jitter([205, 150, 105], 0.35, rand) : jitter([246, 242, 232], 0.1, rand);
      if (rand() < 0.78) {
        // open tray, eggs visible
        const rows = pick([2, 2, 3, 3, 4], rand), cols = pick([3, 4, 5, 6, 6], rand);
        rect(img, x, y + h * 0.15, w, h * 0.85, tray, { shade: 0.4, r: 3 });
        const cw = w / cols, ch = (h * 0.95) / rows;
        const missing = rand() * 0.35;
        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            const cx = x + cw * (c + 0.5), cy = y + h * 0.05 + ch * (r + 0.5);
            ellipse(img, cx, cy + ch * 0.12, cw * 0.44, ch * 0.32, tray.map((v) => v * 0.78), { shade: 0.3, gloss: 0 });
            if (rand() < missing) continue;
            ellipse(img, cx, cy, cw * range(0.33, 0.4, rand), ch * range(0.38, 0.45, rand), jitter(eggC, 0.08, rand), { shade: 0.7, gloss: 0.18 });
          }
        }
      } else {
        // closed carton: bumpy pulp lid
        const cols = pick([3, 4, 5, 6], rand);
        rect(img, x, y + h * 0.3, w, h * 0.7, tray, { shade: 0.4 });
        for (let c = 0; c < cols; c++) ellipse(img, x + (w / cols) * (c + 0.5), y + h * 0.32, w / cols / 2.1, h * 0.28, tray, { shade: 0.9, gloss: 0.1 });
        rect(img, x, y + h * 0.58, w, h * 0.04, tray.map((v) => v * 0.7), { shade: 0 });
        if (rand() < 0.6) rect(img, x + w * 0.3, y + h * 0.66, w * 0.4, h * 0.22, eggC, { shade: 0.2 });
      }
    },
  },
  cheese: {
    aspect: [0.35, 0.8],
    paint(img, x, y, w, h, rand) {
      const c = jitter(pick([[244, 196, 60], [236, 150, 40], [250, 222, 120], [246, 236, 200]], rand), 0.25, rand);
      if (rand() < 0.5) {
        poly(img, [[x, y + h], [x + w, y + h], [x + w, y + h * 0.15], [x + w * 0.05, y + h * 0.7]], c, { shade: 0.5 });
      } else rect(img, x, y, w, h, c, { shade: 0.5, r: 2 });
      const holes = Math.floor(rand() * 5);
      for (let i = 0; i < holes; i++) ellipse(img, range(x + w * 0.2, x + w * 0.8, rand), range(y + h * 0.5, y + h * 0.85, rand), w * 0.05, h * 0.06, c.map((v) => v * 0.82), { shade: 0, gloss: 0 });
      if (rand() < 0.5) rect(img, x, y, w, h, [255, 255, 255], { alpha: 0.18, shade: 0 });
    },
  },
  butter: {
    aspect: [0.3, 0.6],
    paint(img, x, y, w, h, rand) {
      if (rand() < 0.5) {
        rect(img, x, y, w, h, jitter([248, 228, 150], 0.15, rand), { shade: 0.5 });
        rect(img, x, y + h * 0.35, w, h * 0.3, jitter(pick([[220, 180, 60], [200, 40, 40], [40, 100, 190]], rand), 0.3, rand), { shade: 0.3 });
      } else {
        // tub with lid
        rect(img, x + w * 0.05, y + h * 0.3, w * 0.9, h * 0.7, jitter([245, 232, 170], 0.2, rand), { r: 4 });
        rect(img, x, y, w, h * 0.34, jitter(pick([[240, 200, 40], [60, 140, 60], [230, 230, 220]], rand), 0.25, rand), { r: 4 });
      }
    },
  },
  yogurt: {
    aspect: [0.7, 1.3],
    paint(img, x, y, w, h, rand) {
      const cups = pick([1, 1, 2, 3], rand);
      const cw = w / cups;
      for (let i = 0; i < cups; i++) {
        const cx = x + cw * i;
        const body = jitter(pick([[250, 250, 248], [250, 220, 230], [220, 235, 250], [250, 245, 210]], rand), 0.15, rand);
        poly(img, [[cx + cw * 0.05, y + h * 0.12], [cx + cw * 0.95, y + h * 0.12], [cx + cw * 0.85, y + h], [cx + cw * 0.15, y + h]], body, { shade: 0.6 });
        rect(img, cx, y, cw, h * 0.13, jitter(pick([[200, 200, 210], [230, 60, 110], [80, 120, 220], [240, 160, 30]], rand), 0.25, rand), { r: 2, shade: 0.3 });
        ellipse(img, cx + cw * 0.5, y + h * 0.55, cw * 0.25, h * 0.15, jitter(pick([[230, 70, 90], [120, 60, 160], [250, 180, 40], [90, 170, 80]], rand), 0.3, rand), { shade: 0.3 });
      }
    },
  },
  juice: {
    aspect: [1.6, 2.8],
    paint(img, x, y, w, h, rand) {
      const juice = jitter(pick([[245, 140, 30], [250, 170, 40], [220, 60, 60], [240, 210, 80], [140, 30, 60]], rand), 0.25, rand);
      if (rand() < 0.5) {
        rect(img, x, y + h * 0.12, w, h * 0.88, juice, { shade: 0.6 });
        poly(img, [[x, y + h * 0.12], [x + w / 2, y], [x + w, y + h * 0.12]], juice.map((v) => v * 0.9));
        ellipse(img, x + w / 2, y + h * 0.55, w * 0.3, w * 0.3, jitter([250, 200, 60], 0.3, rand), { shade: 0.5 });
      } else {
        rect(img, x + w * 0.32, y, w * 0.36, h * 0.08, jitter(pick(CAP_COLORS, rand), 0.3, rand), { r: 2 });
        rect(img, x + w * 0.2, y + h * 0.07, w * 0.6, h * 0.12, juice, { alpha: 0.85, r: 3 });
        rect(img, x, y + h * 0.17, w, h * 0.83, juice, { alpha: 0.88, r: w * 0.18, shade: 0.7 });
        rect(img, x, y + h * 0.45, w, h * 0.25, jitter([250, 250, 240], 0.2, rand), { shade: 0.3 });
      }
    },
  },
  water: {
    aspect: [2.2, 3.4],
    paint(img, x, y, w, h, rand) {
      const cap = jitter(pick([[30, 90, 200], [40, 140, 220], [240, 240, 240], [40, 160, 90]], rand), 0.3, rand);
      rect(img, x + w * 0.33, y, w * 0.34, h * 0.06, cap, { r: 2 });
      rect(img, x + w * 0.22, y + h * 0.05, w * 0.56, h * 0.1, [205, 228, 245], { alpha: 0.55, r: 3 });
      rect(img, x, y + h * 0.14, w, h * 0.86, [200, 226, 246], { alpha: 0.55, r: w * 0.2, shade: 0.8 });
      for (let i = 0; i < 4; i++) rect(img, x, y + h * (0.3 + i * 0.15), w, h * 0.015, [150, 190, 230], { alpha: 0.6, shade: 0 });
      rect(img, x, y + h * 0.42, w, h * 0.16, jitter(pick([[30, 110, 210], [60, 160, 230], [230, 240, 250]], rand), 0.3, rand), { shade: 0.3 });
      rect(img, x + w * 0.15, y + h * 0.2, w * 0.12, h * 0.7, [255, 255, 255], { alpha: 0.5, shade: 0 });
    },
  },
  soda: {
    aspect: [1.5, 2.1],
    paint(img, x, y, w, h, rand) {
      const c = jitter(pick([[200, 20, 30], [30, 60, 160], [30, 140, 60], [190, 190, 200], [240, 140, 20], [20, 20, 25]], rand), 0.25, rand);
      rect(img, x + w * 0.06, y, w * 0.88, h * 0.08, [200, 202, 208], { r: 2 });
      rect(img, x, y + h * 0.06, w, h * 0.88, c, { shade: 0.6 });
      rect(img, x + w * 0.06, y + h * 0.93, w * 0.88, h * 0.07, [180, 182, 190], { r: 2 });
      rect(img, x + w * 0.2, y + h * 0.1, w * 0.1, h * 0.8, [255, 255, 255], { alpha: 0.35, shade: 0 });
      rect(img, x + w * 0.15, y + h * 0.4, w * 0.7, h * 0.12, [250, 250, 250], { alpha: 0.75, shade: 0 });
    },
  },
  apple: {
    aspect: [0.85, 1.05],
    paint(img, x, y, w, h, rand) {
      const c = jitter(pick([[200, 30, 40], [180, 25, 35], [150, 200, 70], [220, 60, 50], [235, 200, 70]], rand), 0.25, rand);
      ellipse(img, x + w * 0.37, y + h * 0.55, w * 0.37, h * 0.43, c);
      ellipse(img, x + w * 0.63, y + h * 0.55, w * 0.37, h * 0.43, c);
      rect(img, x + w * 0.48, y, w * 0.05, h * 0.18, [100, 70, 40], { shade: 0 });
      if (rand() < 0.5) ellipse(img, x + w * 0.62, y + h * 0.1, w * 0.12, h * 0.06, [70, 150, 50], { shade: 0.2 });
    },
  },
  orange: {
    aspect: [0.92, 1.05],
    paint(img, x, y, w, h, rand) {
      const c = jitter([245, 140, 20], 0.2, rand);
      ellipse(img, x + w / 2, y + h / 2, w / 2, h / 2, c, { gloss: 0.15 });
      for (let i = 0; i < 40; i++) {
        const a = rand() * Math.PI * 2, r = rand() * 0.9;
        const px = x + w / 2 + Math.cos(a) * r * w / 2, py = y + h / 2 + Math.sin(a) * r * h / 2;
        put(img, Math.round(px), Math.round(py), c, 0.5, 0.85);
      }
      ellipse(img, x + w * 0.5, y + h * 0.08, w * 0.05, h * 0.04, [90, 110, 40], { shade: 0 });
    },
  },
  banana: {
    aspect: [0.4, 0.75],
    paint(img, x, y, w, h, rand) {
      const c = jitter([242, 212, 64], 0.2, rand);
      const n = pick([2, 3, 4], rand);
      for (let k = 0; k < n; k++) {
        const off = (k / n) * h * 0.45;
        for (let t = 0; t <= 1; t += 0.02) {
          const cx = x + w * (0.08 + 0.84 * t);
          const cy = y + h * 0.25 + off + Math.sin(t * Math.PI) * -h * 0.22 + h * 0.3;
          const r = h * 0.11 * Math.sin(Math.PI * (0.1 + 0.8 * t));
          ellipse(img, cx, cy, r + 1, r + 1, c, { shade: 0.4, gloss: 0 });
        }
        ellipse(img, x + w * 0.08, y + h * 0.55 + off, h * 0.04, h * 0.04, [90, 70, 30], { shade: 0 });
      }
    },
  },
  tomato: {
    aspect: [0.8, 0.95],
    paint(img, x, y, w, h, rand) {
      ellipse(img, x + w / 2, y + h * 0.55, w / 2, h * 0.45, jitter([220, 40, 30], 0.2, rand), { gloss: 0.3 });
      for (let i = 0; i < 5; i++) {
        const a = (i / 5) * Math.PI * 2;
        ellipse(img, x + w / 2 + Math.cos(a) * w * 0.12, y + h * 0.13 + Math.sin(a) * h * 0.05, w * 0.1, h * 0.04, [60, 130, 40], { shade: 0 });
      }
    },
  },
  lettuce: {
    aspect: [0.7, 1.1],
    paint(img, x, y, w, h, rand) {
      const base = jitter(pick([[110, 175, 60], [70, 140, 50], [150, 200, 90], [50, 110, 50]], rand), 0.25, rand);
      for (let i = 0; i < 9; i++) {
        ellipse(img, range(x + w * 0.25, x + w * 0.75, rand), range(y + h * 0.3, y + h * 0.7, rand), w * range(0.22, 0.32, rand), h * range(0.22, 0.32, rand), jitter(base, 0.15, rand), { shade: 0.6, gloss: 0.1 });
      }
      for (let i = 0; i < 4; i++) rect(img, x + w * (0.3 + i * 0.12), y + h * 0.3, w * 0.02, h * 0.45, [200, 230, 160], { alpha: 0.5, shade: 0 });
    },
  },
  carrot: {
    aspect: [0.3, 0.6],
    paint(img, x, y, w, h, rand) {
      const n = pick([2, 3, 4, 5], rand);
      for (let k = 0; k < n; k++) {
        const cy = y + h * ((k + 0.5) / n);
        const th = (h / n) * 0.42;
        poly(img, [[x + w * 0.15, cy - th], [x + w * 0.98, cy], [x + w * 0.15, cy + th]], jitter([240, 120, 30], 0.15, rand), { shade: 0.5 });
        poly(img, [[x, cy - th * 0.8], [x + w * 0.17, cy], [x, cy + th * 0.8]], [70, 150, 50], { shade: 0.2 });
      }
    },
  },
  broccoli: {
    aspect: [0.9, 1.2],
    paint(img, x, y, w, h, rand) {
      rect(img, x + w * 0.4, y + h * 0.5, w * 0.2, h * 0.5, [150, 190, 100], { shade: 0.4 });
      const g = jitter([50, 110, 40], 0.25, rand);
      for (let i = 0; i < 14; i++) ellipse(img, range(x + w * 0.18, x + w * 0.82, rand), range(y + h * 0.15, y + h * 0.5, rand), w * 0.16, h * 0.13, jitter(g, 0.15, rand), { shade: 0.8, gloss: 0 });
    },
  },
  cucumber: {
    aspect: [0.25, 0.5],
    paint(img, x, y, w, h, rand) {
      const n = pick([1, 2, 3], rand);
      for (let k = 0; k < n; k++) {
        const cy = y + h * ((k + 0.5) / n), r = (h / n) * 0.42;
        const c = jitter(pick([[45, 100, 40], [60, 120, 50], [35, 80, 35]], rand), 0.2, rand);
        rect(img, x + w * 0.05, cy - r, w * 0.9, r * 2, c, { r: r * 0.95, shade: 0.7 });
        for (let i = 0; i < 12; i++) ellipse(img, range(x + w * 0.1, x + w * 0.9, rand), cy + range(-r * 0.6, r * 0.6, rand), 1.5, 1.5, [150, 190, 110], { shade: 0, gloss: 0 });
        rect(img, x + w * 0.1, cy - r * 0.6, w * 0.8, r * 0.25, [255, 255, 255], { alpha: 0.18, shade: 0 });
      }
    },
  },
  pepper: {
    aspect: [1.0, 1.25],
    paint(img, x, y, w, h, rand) {
      const c = jitter(pick([[220, 30, 30], [245, 200, 30], [60, 150, 50], [245, 130, 20]], rand), 0.2, rand);
      ellipse(img, x + w * 0.3, y + h * 0.58, w * 0.3, h * 0.4, c, { gloss: 0.35 });
      ellipse(img, x + w * 0.7, y + h * 0.58, w * 0.3, h * 0.4, c, { gloss: 0.35 });
      ellipse(img, x + w * 0.5, y + h * 0.6, w * 0.28, h * 0.38, c.map((v) => v * 0.92), { gloss: 0.2 });
      rect(img, x + w * 0.45, y, w * 0.1, h * 0.2, [70, 130, 50], { shade: 0.2 });
    },
  },
  lemon: {
    aspect: [0.7, 0.85],
    paint(img, x, y, w, h, rand) {
      const c = jitter(pick([[245, 225, 60], [130, 190, 60]], rand), 0.15, rand);
      ellipse(img, x + w / 2, y + h / 2, w * 0.44, h / 2, c, { gloss: 0.2 });
      ellipse(img, x + w * 0.05, y + h / 2, w * 0.07, h * 0.1, c);
      ellipse(img, x + w * 0.95, y + h / 2, w * 0.07, h * 0.1, c);
    },
  },
  grapes: {
    aspect: [1.1, 1.5],
    paint(img, x, y, w, h, rand) {
      const c = jitter(pick([[90, 40, 90], [120, 50, 100], [170, 200, 90], [60, 30, 60]], rand), 0.2, rand);
      const r = w * 0.12;
      for (let row = 0; row < 6; row++) {
        const n = Math.max(1, 5 - Math.floor(row * 0.8));
        for (let i = 0; i < n; i++) {
          const cx = x + w / 2 + (i - (n - 1) / 2) * r * 1.7;
          ellipse(img, cx, y + h * 0.12 + row * r * 1.55, r, r * 1.1, jitter(c, 0.08, rand), { gloss: 0.35 });
        }
      }
      rect(img, x + w * 0.48, y, w * 0.04, h * 0.1, [110, 90, 50], { shade: 0 });
    },
  },
  strawberry: {
    aspect: [0.45, 0.8],
    paint(img, x, y, w, h, rand) {
      rect(img, x, y, w, h, [230, 240, 245], { alpha: 0.35, r: 3, shade: 0.2 });
      const n = pick([4, 6, 8], rand);
      for (let i = 0; i < n; i++) {
        const cx = range(x + w * 0.15, x + w * 0.85, rand), cy = range(y + h * 0.3, y + h * 0.8, rand);
        const s = w * range(0.1, 0.15, rand);
        poly(img, [[cx - s, cy - s * 0.4], [cx + s, cy - s * 0.4], [cx, cy + s * 1.2]], jitter([215, 30, 45], 0.15, rand), { shade: 0.6 });
        ellipse(img, cx, cy - s * 0.4, s, s * 0.45, jitter([215, 30, 45], 0.15, rand));
        ellipse(img, cx, cy - s * 0.75, s * 0.6, s * 0.2, [60, 140, 50], { shade: 0 });
      }
    },
  },
  meat: {
    aspect: [0.3, 0.6],
    paint(img, x, y, w, h, rand) {
      rect(img, x, y, w, h, pick([[245, 245, 245], [30, 30, 35], [230, 230, 225]], rand), { r: 4, shade: 0.3 });
      const m = jitter(pick([[200, 70, 75], [225, 130, 120], [180, 50, 60], [235, 170, 140]], rand), 0.2, rand);
      ellipse(img, x + w / 2, y + h / 2, w * 0.42, h * 0.36, m, { shade: 0.5, gloss: 0.2 });
      for (let i = 0; i < 6; i++) rect(img, range(x + w * 0.2, x + w * 0.7, rand), range(y + h * 0.3, y + h * 0.65, rand), w * 0.1, h * 0.03, [250, 230, 225], { alpha: 0.6, shade: 0 });
      rect(img, x, y, w, h * 0.3, [255, 255, 255], { alpha: 0.2, shade: 0 });
      if (rand() < 0.6) rect(img, x + w * 0.65, y + h * 0.65, w * 0.25, h * 0.25, [250, 250, 240], { shade: 0 });
    },
  },
  bread: {
    aspect: [0.4, 0.7],
    paint(img, x, y, w, h, rand) {
      const crust = jitter(pick([[190, 130, 70], [160, 100, 50], [210, 160, 100]], rand), 0.2, rand);
      rect(img, x, y + h * 0.3, w, h * 0.7, crust, { r: 4 });
      for (let i = 0; i < 4; i++) ellipse(img, x + w * (0.14 + i * 0.24), y + h * 0.35, w * 0.15, h * 0.3, crust, { gloss: 0.1 });
      for (let i = 1; i < 5; i++) rect(img, x + w * i * 0.2, y + h * 0.15, w * 0.012, h * 0.4, crust.map((v) => v * 0.75), { shade: 0 });
      if (rand() < 0.5) rect(img, x, y, w, h, [250, 250, 255], { alpha: 0.2, shade: 0 });
    },
  },
  ketchup: {
    aspect: [2.0, 2.8],
    paint(img, x, y, w, h, rand) {
      const c = jitter(pick([[200, 20, 20], [180, 20, 25], [240, 200, 40]], rand), 0.15, rand);
      rect(img, x + w * 0.1, y, w * 0.8, h * 0.14, pick([[245, 245, 245], [30, 30, 30], [220, 40, 30]], rand), { r: 3 });
      rect(img, x, y + h * 0.12, w, h * 0.88, c, { r: w * 0.28, shade: 0.7 });
      rect(img, x + w * 0.1, y + h * 0.42, w * 0.8, h * 0.28, [250, 245, 230], { r: 4, shade: 0.2 });
    },
  },
  jam: {
    aspect: [1.0, 1.4],
    paint(img, x, y, w, h, rand) {
      const fill = jitter(pick([[120, 20, 60], [180, 30, 50], [240, 140, 30], [100, 40, 120], [210, 160, 40]], rand), 0.2, rand);
      rect(img, x + w * 0.05, y, w * 0.9, h * 0.18, pick([[200, 200, 205], [220, 60, 60], [240, 190, 40]], rand), { r: 2 });
      rect(img, x, y + h * 0.16, w, h * 0.84, fill, { r: 5, shade: 0.6 });
      rect(img, x + w * 0.12, y + h * 0.45, w * 0.76, h * 0.3, [248, 244, 228], { shade: 0.2 });
      rect(img, x + w * 0.1, y + h * 0.2, w * 0.08, h * 0.7, [255, 255, 255], { alpha: 0.35, shade: 0 });
    },
  },
  leftovers: {
    aspect: [0.35, 0.7],
    paint(img, x, y, w, h, rand) {
      const lid = jitter(pick([[60, 120, 220], [230, 80, 80], [80, 180, 100], [230, 230, 235], [240, 170, 40]], rand), 0.2, rand);
      rect(img, x, y + h * 0.18, w, h * 0.82, [225, 232, 236], { alpha: 0.5, r: 4 });
      const food = jitter(pick([[170, 100, 50], [220, 160, 80], [200, 90, 40], [240, 220, 160], [120, 150, 60]], rand), 0.25, rand);
      rect(img, x + w * 0.05, y + h * 0.4, w * 0.9, h * 0.55, food, { shade: 0.4 });
      for (let i = 0; i < 10; i++) ellipse(img, range(x + w * 0.1, x + w * 0.9, rand), range(y + h * 0.45, y + h * 0.9, rand), w * 0.05, h * 0.06, jitter(food, 0.3, rand), { shade: 0.2 });
      rect(img, x - 1, y, w + 2, h * 0.2, lid, { r: 3, shade: 0.4 });
    },
  },
};

export const ITEM_IDS = Object.keys(PAINTERS);

// --- fridge backgrounds ------------------------------------------------------

const FRIDGE_WALLS = [[238, 240, 242], [226, 230, 234], [244, 244, 240], [214, 222, 230], [232, 236, 240], [205, 210, 215]];

export function paintFridgeBackground(img, rand) {
  const wall = jitter(pick(FRIDGE_WALLS, rand), 0.25, rand);
  const { width: W, height: H } = img;
  const warm = rand() < 0.5 ? [255, 246, 228] : [235, 245, 255];
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      // interior light glow from the top + vignette
      const v = y / H, u = x / W - 0.5;
      const f = 1.04 - 0.16 * v - 0.25 * u * u;
      const i = (y * W + x) * 4;
      img.data[i] = clamp(wall[0] * f * (warm[0] / 255));
      img.data[i + 1] = clamp(wall[1] * f * (warm[1] / 255));
      img.data[i + 2] = clamp(wall[2] * f * (warm[2] / 255));
    }
  }
}

function augment(img, rand, strength = 1) {
  // global exposure + white balance + contrast + sensor noise
  const exp = 1 + (rand() - 0.5) * 0.35 * strength;
  const wb = [1 + (rand() - 0.5) * 0.12 * strength, 1, 1 + (rand() - 0.5) * 0.12 * strength];
  const con = 1 + (rand() - 0.5) * 0.3 * strength;
  const noise = 4 + rand() * 8 * strength;
  const d = img.data;
  for (let i = 0; i < d.length; i += 4) {
    const n = (rand() - 0.5) * noise;
    for (let c = 0; c < 3; c++) d[i + c] = clamp(((d[i + c] * exp * wb[c] - 128) * con + 128) + n);
  }
  return img;
}

/**
 * One training crop: a single item with a little fridge background around it.
 */
export function itemCrop(id, seed, size = 72) {
  const rand = mulberry32(seed);
  const [a0, a1] = PAINTERS[id].aspect;
  const aspect = range(a0, a1, rand);
  const margin = range(0.04, 0.16, rand);
  let w = size, h = Math.round(size * aspect);
  if (h > size * 1.6) { h = Math.round(size * 1.6); w = Math.round(h / aspect); }
  const W = Math.round(w * (1 + 2 * margin)), H = Math.round(h * (1 + 2 * margin));
  const img = createImage(W, H);
  paintFridgeBackground(img, rand);
  PAINTERS[id].paint(img, (W - w) / 2 + range(-2, 2, rand), (H - h) / 2 + range(-2, 2, rand), w, h, rand);
  return augment(img, rand);
}

/** Background-only crop (fridge wall, glass shelf edge, door bin...). */
export function backgroundCrop(seed, size = 72) {
  const rand = mulberry32(seed);
  const W = Math.round(size * range(0.5, 1.6, rand)), H = Math.round(size * range(0.5, 1.6, rand));
  const img = createImage(W, H);
  paintFridgeBackground(img, rand);
  const kind = rand();
  if (kind < 0.35) {
    const y = range(0.2, 0.8, rand) * H;
    rect(img, 0, y, W, H * 0.06, [250, 252, 255], { alpha: 0.7, shade: 0 });
    rect(img, 0, y + H * 0.06, W, H * 0.02, [150, 160, 170], { alpha: 0.6, shade: 0 });
  } else if (kind < 0.55) {
    rect(img, 0, H * 0.4, W, H * 0.6, [215, 225, 235], { alpha: 0.45, shade: 0.2 });
  } else if (kind < 0.7) {
    ellipse(img, W * range(0.2, 0.8, rand), H * range(0.1, 0.5, rand), W * 0.3, H * 0.2, [255, 255, 255], { alpha: 0.5, shade: 0, gloss: 0 });
  }
  return augment(img, rand);
}

/**
 * A whole fridge scene with shelves and items. Returns the image and the
 * ground-truth boxes (used for scene-level training, tests and the demo).
 */
export function composeFridge(seed, { width = 600, height = 800, items } = {}) {
  const rand = mulberry32(seed);
  const img = createImage(width, height);
  paintFridgeBackground(img, rand);
  const shelves = pick([3, 4], rand);
  const shelfH = height / shelves;
  const truth = [];
  const pool = items ? [...items] : null;
  for (let s = 0; s < shelves; s++) {
    const floor = (s + 1) * shelfH - 6;
    // glass shelf
    rect(img, 0, floor, width, 8, [248, 250, 255], { alpha: 0.8, shade: 0 });
    rect(img, 0, floor + 8, width, 3, [140, 150, 160], { alpha: 0.6, shade: 0 });
    let x = range(10, 30, rand);
    while (x < width - 60) {
      const id = pool ? pool.shift() : pick(ITEM_IDS, rand);
      if (!id) break;
      const [a0, a1] = PAINTERS[id].aspect;
      const aspect = range(a0, a1, rand);
      let h = shelfH * range(0.45, 0.8, rand);
      let w = h / aspect;
      if (w > width * 0.42) { w = width * 0.42; h = w * aspect; }
      if (h > shelfH - 20) { h = shelfH - 20; w = h / aspect; }
      if (x + w > width - 8) break;
      const y = floor - h;
      PAINTERS[id].paint(img, x, y, w, h, rand);
      truth.push({ id, box: { x, y, w, h } });
      x += w + range(12, 40, rand);
    }
  }
  augment(img, rand, 0.6);
  return { img, truth };
}
