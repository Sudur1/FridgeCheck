// Colour-space helpers shared by the browser and Node training scripts.

/** sRGB (0-255) -> CIE L*a*b* (D65). L in [0,100], a/b roughly [-128,127]. */
export function rgbToLab(r, g, b) {
  let R = r / 255, G = g / 255, B = b / 255;
  R = R > 0.04045 ? ((R + 0.055) / 1.055) ** 2.4 : R / 12.92;
  G = G > 0.04045 ? ((G + 0.055) / 1.055) ** 2.4 : G / 12.92;
  B = B > 0.04045 ? ((B + 0.055) / 1.055) ** 2.4 : B / 12.92;
  let x = (R * 0.4124 + G * 0.3576 + B * 0.1805) / 0.95047;
  let y = R * 0.2126 + G * 0.7152 + B * 0.0722;
  let z = (R * 0.0193 + G * 0.1192 + B * 0.9505) / 1.08883;
  const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  x = f(x); y = f(y); z = f(z);
  return [116 * y - 16, 500 * (x - y), 200 * (y - z)];
}

/** sRGB (0-255) -> [hue 0-360, saturation 0-1, value 0-1] */
export function rgbToHsv(r, g, b) {
  r /= 255; g /= 255; b /= 255;
  const max = Math.max(r, g, b), min = Math.min(r, g, b);
  const d = max - min;
  let h = 0;
  if (d) {
    if (max === r) h = ((g - b) / d) % 6;
    else if (max === g) h = (b - r) / d + 2;
    else h = (r - g) / d + 4;
    h *= 60;
    if (h < 0) h += 360;
  }
  return [h, max ? d / max : 0, max];
}

/**
 * Convert a whole RGBA image to three Float32 Lab planes.
 * Cached on the image object because several stages need it.
 */
export function labPlanes(img) {
  if (img._lab) return img._lab;
  const n = img.width * img.height;
  const L = new Float32Array(n), A = new Float32Array(n), B = new Float32Array(n);
  const d = img.data;
  for (let i = 0; i < n; i++) {
    const [l, a, b] = rgbToLab(d[i * 4], d[i * 4 + 1], d[i * 4 + 2]);
    L[i] = l; A[i] = a; B[i] = b;
  }
  img._lab = { L, A, B };
  return img._lab;
}

/** Deterministic PRNG so training and tests are reproducible. */
export function mulberry32(seed) {
  let a = seed >>> 0;
  return function rand() {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Nearest-neighbour + box-filter resize of an RGBA image region. */
export function cropResize(img, box, outW, outH) {
  const out = new Uint8ClampedArray(outW * outH * 4);
  const sx = box.w / outW, sy = box.h / outH;
  for (let y = 0; y < outH; y++) {
    for (let x = 0; x < outW; x++) {
      // average a 2x2 sample grid inside the source cell (cheap anti-aliasing)
      let r = 0, g = 0, b = 0, c = 0;
      for (let dy = 0.25; dy < 1; dy += 0.5) {
        for (let dx = 0.25; dx < 1; dx += 0.5) {
          const px = Math.min(img.width - 1, Math.max(0, Math.floor(box.x + (x + dx) * sx)));
          const py = Math.min(img.height - 1, Math.max(0, Math.floor(box.y + (y + dy) * sy)));
          const i = (py * img.width + px) * 4;
          r += img.data[i]; g += img.data[i + 1]; b += img.data[i + 2]; c++;
        }
      }
      const o = (y * outW + x) * 4;
      out[o] = r / c; out[o + 1] = g / c; out[o + 2] = b / c; out[o + 3] = 255;
    }
  }
  return { width: outW, height: outH, data: out };
}
