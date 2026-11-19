#!/usr/bin/env node
// Download real, box-annotated food photos from Google Open Images (V7).
//   npm run fetch-openimages            (~3,500 photos, ~1 GB transfer, ~80 MB kept)
//   PER_CLASS=120 npm run fetch-openimages   (smaller)
//
// Output:
//   datasets/openimages/        YOLO layout (data.yaml, images/, labels/) used by `npm run train`
//   eval/openimages-fridge/     real fridge photos held out for `npm run eval` (never trained on)
// Licences: annotations CC BY 4.0, images CC BY 2.0 (see Open Images site).

import { createReadStream, existsSync, mkdirSync, writeFileSync, rmSync } from 'node:fs';
import { createInterface } from 'node:readline';
import { join, dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { pipeline } from 'node:stream/promises';
import { createWriteStream } from 'node:fs';
import { Readable } from 'node:stream';
import { mulberry32 } from '../public/js/ml/color.js';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const META = join(ROOT, 'datasets', '_openimages_meta');
const OUT = join(ROOT, 'datasets', 'openimages');
const EVAL = join(ROOT, 'eval', 'openimages-real');
const PER_CLASS = Number(process.env.PER_CLASS) || 260;
const NEG_PER_CLASS = Math.round(PER_CLASS / 4);
const EVAL_FRIDGES = 40;

// Open Images class -> FridgeCheck item ('background' = real food we do NOT sell as an item: hard negative)
const MAP = {
  Egg: 'eggs', Banana: 'banana', 'Orange (fruit)': 'orange', Apple: 'apple', Tomato: 'tomato',
  'Bell pepper': 'pepper', Cucumber: 'cucumber', Zucchini: 'cucumber', Cabbage: 'lettuce', Carrot: 'carrot',
  Broccoli: 'broccoli', 'Lemon (plant)': 'lemon', Strawberry: 'strawberry', Grape: 'grapes', Bread: 'bread',
  Cheese: 'cheese', Milk: 'milk', Juice: 'juice', 'Tin can': 'soda',
  Mushroom: 'background', Potato: 'background', Pear: 'background', Peach: 'background',
  Grapefruit: 'background', Radish: 'background', Pumpkin: 'background', 'Garden Asparagus': 'background',
};
const FRIDGE = 'Refrigerator';
const NAMES = [...new Set(Object.values(MAP))];

const SPLITS = [
  { name: 'validation', csv: 'https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv' },
  { name: 'test', csv: 'https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv' },
];
const imageUrl = (split, id) => `https://open-images-dataset.s3.amazonaws.com/${split}/${id}.jpg`;

async function download(url, file) {
  if (existsSync(file)) return;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${res.status} ${url}`);
  await pipeline(Readable.fromWeb(res.body), createWriteStream(file));
}

async function main() {
  const sharp = (await import('sharp')).default;
  mkdirSync(META, { recursive: true });
  console.log('\n📦 Open Images → FridgeCheck\n');

  // class names -> MIDs
  await download('https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv', join(META, 'classes.csv'));
  const mid = new Map();
  const { readFileSync } = await import('node:fs');
  for (const line of readFileSync(join(META, 'classes.csv'), 'utf8').split('\n')) {
    const i = line.indexOf(',');
    const name = line.slice(i + 1).trim();
    if (MAP[name] || name === FRIDGE) mid.set(line.slice(0, i), name);
  }

  // stream the box lists, keep only our classes
  const images = new Map(); // id -> {split, boxes:[{name, x0,x1,y0,y1}], fridge}
  for (const s of SPLITS) {
    const file = join(META, `${s.name}-bbox.csv`);
    if (!existsSync(file)) { console.log(`⬇ ${s.name} box list`); await download(s.csv, file); }
    const rl = createInterface({ input: createReadStream(file) });
    for await (const line of rl) {
      const c = line.split(',');
      const name = mid.get(c[2]);
      if (!name || c[11] === '1') continue; // skip drawings (IsDepiction)
      const id = c[0];
      const img = images.get(id) || images.set(id, { id, split: s.name, boxes: [], fridge: false }).get(id);
      if (name === FRIDGE) { img.fridge = true; continue; }
      img.boxes.push({ name, x0: +c[4], x1: +c[5], y0: +c[6], y1: +c[7] });
    }
  }
  console.log(`  ${images.size} candidate photos`);

  // held-out evaluation: real fridge photos with 2+ of our items, from the test split
  const rand = mulberry32(7);
  const shuffled = [...images.values()].sort(() => rand() - 0.5);
  const isItem = (b) => MAP[b.name] !== 'background';
  const evalSet = shuffled.filter((im) => im.split === 'test' && im.fridge && im.boxes.filter(isItem).length >= 2).slice(0, EVAL_FRIDGES);
  const evalIds = new Set(evalSet.map((im) => im.id));

  // training selection: N photos per class (boxes big enough to learn from), plus all other fridge photos
  const area = (b) => (b.x1 - b.x0) * (b.y1 - b.y0);
  const chosen = new Map();
  const quota = {};
  for (const im of shuffled) {
    if (evalIds.has(im.id)) continue;
    if (im.fridge) { chosen.set(im.id, im); continue; }
    for (const b of im.boxes) {
      const target = MAP[b.name];
      const max = target === 'background' ? NEG_PER_CLASS : PER_CLASS;
      if (area(b) < 0.015 || (quota[b.name] || 0) >= max) continue;
      quota[b.name] = (quota[b.name] || 0) + 1;
      chosen.set(im.id, im);
      break;
    }
  }
  console.log(`  training photos: ${chosen.size}  ·  held-out fridge photos: ${evalSet.length}`);

  for (const d of [join(OUT, 'images'), join(OUT, 'labels'), join(EVAL, 'images'), join(EVAL, 'labels')]) mkdirSync(d, { recursive: true });
  writeFileSync(join(OUT, 'data.yaml'), `# Open Images V7 subset (CC BY 4.0 annotations, CC BY 2.0 images)\nnames: [${NAMES.map((n) => `'${n}'`).join(', ')}]\n`);
  writeFileSync(join(EVAL, 'data.yaml'), `names: [${NAMES.map((n) => `'${n}'`).join(', ')}]\n`);

  const jobs = [...[...chosen.values()].map((im) => [im, OUT]), ...evalSet.map((im) => [im, EVAL])];
  let done = 0, failed = 0, bytes = 0;
  const worker = async () => {
    while (jobs.length) {
      const [im, dir] = jobs.shift();
      const out = join(dir, 'images', `${im.id}.jpg`);
      try {
        if (!existsSync(out)) {
          const res = await fetch(imageUrl(im.split, im.id));
          if (!res.ok) throw new Error(String(res.status));
          const buf = Buffer.from(await res.arrayBuffer());
          bytes += buf.length;
          await sharp(buf).rotate().resize(512, 512, { fit: 'inside' }).jpeg({ quality: 82 }).toFile(out);
        }
        const rows = im.boxes.map((b) => {
          const k = NAMES.indexOf(MAP[b.name]);
          return `${k} ${((b.x0 + b.x1) / 2).toFixed(5)} ${((b.y0 + b.y1) / 2).toFixed(5)} ${(b.x1 - b.x0).toFixed(5)} ${(b.y1 - b.y0).toFixed(5)}`;
        });
        writeFileSync(join(dir, 'labels', `${im.id}.txt`), rows.join('\n') + (im.fridge ? '\n# fridge\n' : '\n'));
      } catch {
        failed++;
      }
      if (++done % 100 === 0) process.stdout.write(`\r  ${done} photos · ${(bytes / 1e6).toFixed(0)} MB downloaded · ${failed} failed`);
    }
  };
  await Promise.all(Array.from({ length: 12 }, worker));
  console.log(`\r  ${done} photos · ${(bytes / 1e6).toFixed(0)} MB downloaded · ${failed} failed`);

  // the big CSVs are no longer needed
  for (const s of SPLITS) rmSync(join(META, `${s.name}-bbox.csv`), { force: true });
  console.log('\n✅ Done. Now run:  npm run train   then   npm run eval\n');
}

main().catch((e) => { console.error('❌', e.message); process.exit(1); });
