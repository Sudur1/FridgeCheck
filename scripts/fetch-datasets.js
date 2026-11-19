#!/usr/bin/env node
// Download public training datasets into ./datasets, then run `npm run train`.
//
//   npm run fetch-data                 -> Grocery Store Dataset (GitHub, MIT, ~116 MB)
//   npm run fetch-data -- --all        -> + Freiburg Groceries, Kaggle sets (needs kaggle CLI)
//   ROBOFLOW_API_KEY=xxx npm run fetch-data -- --roboflow
//                                      -> + Roboflow Universe fridge / egg-tray sets (YOLO export)

import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync } from 'node:fs';
import { join, dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const DIR = join(ROOT, 'datasets');
const args = new Set(process.argv.slice(2));
mkdirSync(DIR, { recursive: true });

const has = (cmd) => {
  try { execFileSync('which', [cmd], { stdio: 'ignore' }); return true; } catch { return false; }
};
const run = (cmd, argv, opts = {}) => execFileSync(cmd, argv, { stdio: 'inherit', ...opts });

function gitClone(url, folder) {
  const dest = join(DIR, folder);
  if (existsSync(dest)) return console.log(`✔ ${folder} already present`);
  if (!has('git')) return console.log('✖ git not found — install git to fetch', folder);
  console.log(`⬇ cloning ${url}`);
  run('git', ['clone', '--depth', '1', url, dest]);
}

function kaggle(kind, slug, folder) {
  const dest = join(DIR, folder);
  if (existsSync(dest)) return console.log(`✔ ${folder} already present`);
  if (!has('kaggle')) return console.log(`• ${folder}: install the Kaggle CLI (pip install kaggle) and add your API token, then rerun with --all`);
  mkdirSync(dest, { recursive: true });
  run('kaggle', [kind, 'download', kind === 'competitions' ? '-c' : '-d', slug, '-p', dest, '--unzip']);
}

// Roboflow Universe projects: [workspace, project, version, folder]
const ROBOFLOW = [
  ['karel-cornelis-q2qqg', 'aicook-lcv4d', 1, 'roboflow-aicook'],                 // 516 fridge photos, 30 foods, MIT
  ['fooddetection-essdj', 'fridge-objects', 9, 'roboflow-fridge-objects'],       // CC BY 4.0
  ['whats-in-my-fridge', 'whatsinyourfridge', 1, 'roboflow-whatsinyourfridge'],  // 4,633 photos, 83 foods, CC BY 4.0
  ['smartecofridge', 'smartecofridge', 1, 'roboflow-smartecofridge'],            // home fridge photos (Spanish labels), CC BY 4.0
  ['public-workspace-pw2uu', 'eggtray', 2, 'roboflow-eggtray'],                  // egg trays, public domain
  ['greeshannotate', 'fridge-food-detection', 1, 'roboflow-fridge-food'],        // CC BY 4.0
];

async function roboflow() {
  const key = process.env.ROBOFLOW_API_KEY;
  if (!key) return console.log('• Roboflow: set ROBOFLOW_API_KEY (free account at roboflow.com) and rerun with --roboflow');
  for (const [ws, proj, ver, folder] of ROBOFLOW) {
    const dest = join(DIR, folder);
    if (existsSync(dest)) { console.log(`✔ ${folder} already present`); continue; }
    try {
      // Roboflow may need a little time to prepare the export
      let meta;
      for (let i = 0; i < 24; i++) {
        meta = await fetch(`https://api.roboflow.com/${ws}/${proj}/${ver}/yolov8?api_key=${key}`, { signal: AbortSignal.timeout(60000) }).then((r) => r.json()).catch(() => null);
        if (meta?.export?.link) break;
        await new Promise((r) => setTimeout(r, 5000));
      }
      const link = meta?.export?.link;
      if (!link) { console.log(`✖ ${folder}: no export link (${meta?.error?.message || 'unknown'})`); continue; }
      mkdirSync(dest, { recursive: true });
      const zip = join(dest, 'export.zip');
      // curl streams to disk (with retries) instead of holding hundreds of MB in memory
      run('curl', ['-L', '--fail', '--retry', '3', '-sS', '-o', zip, link]);
      run('unzip', ['-oq', zip, '-d', dest]);
      run('rm', [zip]);
      console.log(`✔ ${folder}`);
    } catch (e) {
      console.log(`✖ ${folder}: ${e.message}`);
    }
  }
}

console.log('\n📦 FridgeCheck dataset fetcher → ./datasets\n');
gitClone('https://github.com/marcusklasson/GroceryStoreDataset.git', 'GroceryStoreDataset');

if (args.has('--all')) {
  const fr = join(DIR, 'freiburg_groceries_dataset');
  gitClone('https://github.com/PhilJd/freiburg_groceries_dataset.git', 'freiburg_groceries_dataset');
  if (existsSync(join(fr, 'download_dataset.py')) && !existsSync(join(fr, 'images')) && has('python3')) {
    run('python3', ['download_dataset.py'], { cwd: fr });
  }
  kaggle('datasets', 'moltean/fruits', 'fruits-360');
  kaggle('datasets', 'heeraldedhia/groceries-dataset', 'groceries');
  kaggle('competitions', 'instacart-market-basket-analysis', 'instacart');
}
if (args.has('--roboflow') || args.has('--all')) await roboflow();

const catalog = JSON.parse(readFileSync(join(ROOT, 'data', 'datasets.json'), 'utf8'));
console.log(`\nMore sources (${catalog.vision.length} vision + ${catalog.baskets.length} basket datasets) are listed in data/datasets.json.`);
console.log('Manual downloads go in ./datasets/<any-folder>. Then run:  npm run train\n');
