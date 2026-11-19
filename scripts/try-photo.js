#!/usr/bin/env node
// Run the app's detector on one photo from the command line.
//   npm run try -- my-fridge.jpg
//   npm run try -- my-fridge.jpg --list milk,eggs,banana,cheese
// Prints what was found and writes <photo>-result.png with the boxes drawn on it.

import { readFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { join, dirname, resolve, basename, extname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { FridgeDetector } from '../public/js/ml/detector.js';
import { getItem, normalizeItem } from '../public/js/ml/labels.js';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
const file = args.find((a) => !a.startsWith('--') && args[args.indexOf(a) - 1] !== '--list' && args[args.indexOf(a) - 1] !== '--out');
if (!file || !existsSync(file)) {
  console.log('Usage: npm run try -- <photo.jpg> [--list milk,eggs,banana] [--out result.png]');
  process.exit(1);
}
const listArg = args.includes('--list') ? args[args.indexOf('--list') + 1] : null;
const list = listArg ? listArg.split(',').map((s) => normalizeItem(s)).filter(Boolean) : null;
const out = args.includes('--out') ? args[args.indexOf('--out') + 1] : join(dirname(file), `${basename(file, extname(file))}-result.png`);

const sharp = (await import('sharp')).default;
const tree = JSON.parse(await readFile(join(ROOT, 'public/models/tree.json'), 'utf8'));
const sf = join(ROOT, 'public/models/detector.json');
const settings = existsSync(sf) ? JSON.parse(await readFile(sf, 'utf8')) : {};
const det = new FridgeDetector(tree, { smoothing: settings.smoothing, minConfidence: settings.minConfidence, sureConfidence: settings.sureConfidence, tta: settings.tta, listRescue: settings.listRescue });

// same preprocessing as the website: longest side 900 px
const { data, info } = await sharp(file).rotate().resize(900, 900, { fit: 'inside', withoutEnlargement: true }).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
const img = { width: info.width, height: info.height, data: new Uint8ClampedArray(data.buffer, data.byteOffset, data.length) };
const { detections, proposals, ms } = await det.detect(img, () => {}, list ? { allowed: list } : {});

console.log(`\n📷 ${file}  (${img.width}×${img.height}, ${proposals} regions checked in ${ms} ms)`);
console.log(list ? `   list mode: ${list.join(', ')}` : '   all items mode');
if (!detections.length) console.log('   nothing found');
for (const d of detections) {
  const it = getItem(d.label);
  console.log(`   ${it.emoji} ${it.name}${d.count > 1 ? ` ×${d.count}` : ''}  ${(d.confidence * 100).toFixed(0)}% ${d.sure ? 'sure    ' : 'ask user'}  at x=${Math.round(d.box.x)} y=${Math.round(d.box.y)} ${Math.round(d.box.w)}×${Math.round(d.box.h)}`);
}

const colors = ['#0f9d7a', '#ff8a3d', '#3b82f6', '#e5484d', '#8b5cf6', '#d97706'];
const svg = `<svg width="${img.width}" height="${img.height}" xmlns="http://www.w3.org/2000/svg">${detections
  .map((d, i) => {
    const c = colors[i % colors.length];
    const name = getItem(d.label).name + (d.count > 1 ? ` x${d.count}` : '');
    return `<rect x="${d.box.x}" y="${d.box.y}" width="${d.box.w}" height="${d.box.h}" fill="none" stroke="${c}" stroke-width="4" rx="6"/>
      <rect x="${d.box.x}" y="${Math.max(0, d.box.y - 24)}" width="${name.length * 10 + 16}" height="24" fill="${c}" rx="4"/>
      <text x="${d.box.x + 8}" y="${Math.max(17, d.box.y - 7)}" font-family="Arial" font-size="16" font-weight="bold" fill="#fff">${name}</text>`;
  })
  .join('')}</svg>`;
await sharp(file).rotate().resize(img.width, img.height).composite([{ input: Buffer.from(svg) }]).png().toFile(out);
console.log(`\n🖼  saved ${out}\n`);
