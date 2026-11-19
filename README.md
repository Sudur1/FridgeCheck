# 🧊 FridgeCheck

Take a photo of your fridge → see **what you have**, **what's missing** from your usual list, and get a **shopping list** to tick off in the store.

No AI APIs, no cloud. Everything runs in the browser using three classic machine-learning algorithms, written from scratch in plain JavaScript:

| Algorithm | File | Job |
|---|---|---|
| **K-Means** | `public/js/ml/kmeans.js` | Splits the photo into colour + position regions (item proposals); finds dominant colours; separates eggs from their tray |
| **Decision Tree** (CART, Gini) → **Random Forest** | `public/js/ml/decisionTree.js`, `randomForest.js` | 30 trees vote on each region: one of 25 fridge items or "background", from 103 hand-crafted features (colour, shape, edge direction, texture) |
| **Apriori** | `public/js/ml/apriori.js` | Mines shopping baskets → "families who buy pasta also buy ketchup" suggestions |

## Run it

```bash
npm install
```

```bash
npm start
```

Open http://localhost:3000. A trained model is already in `public/models/`.

```bash
npm test
```

```bash
npm run train
```

## Training data

`npm run train` builds the training set from:

1. **Real datasets in `./datasets/`** (auto-detected):
   - YOLO exports (any folder with a `data.yaml`, e.g. Roboflow Universe fridge sets) → boxes are cropped
   - Folder-per-class sets (Grocery Store Dataset, Freiburg Groceries, Fruits-360) → folder names mapped to items (`Arla-Standard-Milk` → milk, `MILK` → milk, `Apple Braeburn` → apple)
   - Basket CSVs for Apriori (Kaggle Groceries `Member_number,Date,itemDescription`, Instacart)
2. **Procedural images** (`public/js/ml/synth.js`): painted items and whole fridge scenes with random lighting/colour/noise. Scene proposals are labelled R-CNN style by IoU, and boxes that span several items are taught as "background".

Download real data:

```bash
npm run fetch-data
```

```bash
npm run fetch-data -- --all
```

```bash
ROBOFLOW_API_KEY=your_key npm run fetch-data -- --roboflow
```

The Roboflow step downloads six fridge sets (aicook, fridge-objects, What's in your fridge, SmartEcoFridge, an egg-tray set and a small fridge-food set; MIT / CC BY 4.0 / public domain). Only their `train/` splits are trained on. Then build the evaluation sets:

```bash
npm run make-eval
```

This copies every set's `valid/` split to `eval/fridge-valid` (used only to tune thresholds) and `test/` split to `eval/fridge-test` (never used for any decision). Photos that are near-duplicates of a training photo (the same picture re-uploaded to another Roboflow project) are found with a 64-bit perceptual difference hash and removed, so the test score is not inflated.

### How a region is described (features)

- **103 hand-crafted features**: colour statistics in L\*a\*b\*, hue histograms, K-Means dominant colours, Sobel edges, HOG-style edge directions, LBP texture, foreground shape, egg-blob counts, carton score.
- **Bag of visual words (192 features)**: each 56×56 crop is cut into 49 cells; each cell is a 13-number descriptor (colour, contrast, 8 edge directions). **K-Means (k = 64)** clusters descriptors from the training crops into "visual words"; a region is described by how often each word appears in the whole crop, its top half and its bottom half.

### How the forest is trained

- Regions are labelled **R-CNN style**: K-Means proposals with IoU ≥ 0.55 to a labelled box are that item; boxes covering 2+ items or nothing are "background". Food we don't track (corn, onions, mushrooms...) is also "background".
- **Hard-negative mining**: a first 12-tree forest scans up to 2,500 real fridge photos; every region it wrongly calls food is added as a new "background" example before the final forest is trained.
- The internal held-out accuracy is computed with a **split by photo**, so crops of one photo never sit on both sides.

The full researched list (Roboflow fridge sets, Grocery Store Dataset, Freiburg, Fruits-360, egg-tray sets, MVTec D2S, Instacart, Groceries) with links and licences is in [`data/datasets.json`](data/datasets.json).

## Learning from each family (on the device)

Every answer a parent gives becomes a labelled example: **Yes** / **No** on an "Is this in your fridge?" question, **✕** on a wrong find (on the list chip, or on one box in the photo to remove just that one, e.g. the wrong one of two peppers), and **"We missed something"** followed by a tap on the item in the photo. Each example is the region's feature vector plus the right answer (`background` for "not that").

- The examples are stored only in the browser (`localStorage`, max 300) and never leave the device. "Forget what I taught" deletes them.
- After every answer the app trains a small **personal Decision Tree** (CART) on them in the browser, in milliseconds.
- **Safety gate:** the personal tree only overrides the forest for regions whose hand-crafted features (colour, shape, texture) are within an RMS z-distance of 0.8 of a taught example, measured with the spread of the current photo's regions. The tree and the nearest example must agree. One taught banana therefore doesn't turn everything into bananas.
- **"Check again"** re-decides the same photo instantly with what was taught (no new K-Means).

Tested on two photos of the same fridge at different sizes: teaching "bananas" on one made the bananas a sure find on the other (feature distance 0.39; the next closest region was 1.29), and it fired on no regions in a different fridge. `npm test` includes a check that a taught region comes back and that one example doesn't take over a photo.

### Measured: does it help on later photos of the same fridge? (`npm run eval-personal`)

Held-out photos from three fridges (each Roboflow set was shot in one fridge). A simulated parent answers every Yes/No and taps every missed list item on the first K photos; the next 40 photos of the same fridge are then scored (list mode). The forest is not retrained and no photo is both taught and scored.

| Fridge | Corrected photos | F1 | Items found as "sure" | "Sure" items right | Wrong items / photo |
|---|---|---|---|---|---|
| aicook | 0 | 0.59 | 22% | 100% | 0.05 |
| aicook | 5 | 0.66 | 34% | 89% | 0.20 |
| aicook | 10 | **0.67** | **42%** | 94% | 0.15 |
| fridge-objects | 0 → 10 | 0.64 → 0.64 | 13% → 13% | 80% → 80% | 0.47 → 0.47 |
| SmartEcoFridge | 0 → 10 | 0.43 → 0.43 | 13% → 13% | 100% → 100% | 1.10 → 1.10 |

So: in a fridge where items look much the same from photo to photo (aicook: fixed camera, same products), ten corrected photos nearly double the share of items the app is sure about, at the cost of slightly more wrong items. In the other two fridges the items or camera change too much between photos, the safety gate rarely fires and nothing changes, but nothing gets worse either. The radius 0.8 was chosen from 0.6 (almost never fired), 0.8 and 1.0 (more found, but "sure" accuracy fell to 71% in one fridge).

## Egg trays & milk cartons

These are hard because they're white-on-white and made of repeated parts:

- **Egg trays**: K-Means (k=3) splits the crop into colours, the egg-coloured cluster is eroded to separate touching eggs, then same-sized round blobs are counted → `eggBlobs`, `eggUniformity` features + an egg counter that shows "Eggs ×12".
- **Milk cartons/jugs**: `cartonScore`, `fgRectangularity`, `topBandDelta`, `capDelta` features capture tall, boxy, mostly-white shapes with a coloured band or cap. Sobel edges cut white cartons away from the white fridge wall during segmentation.
- Both get **double the synthetic training examples**, and small "helper" rules can rescue a hesitant tree call.

## Honest accuracy note

Model: **balanced Random Forest** of 30 CART decision trees (`--single-tree` for one tree), 103 features, trained on 42,287 examples: 16,960 from real photos (Google Open Images + Grocery Store Dataset), 15,207 from "copy-paste" scenes (real item cut-outs pasted onto bright fridge shelves), plus procedural images.

Measured with `npm run tune` on 104 real photos the model never saw (settings chosen on a different 98), using realistic family lists:

| | regions labelled right | listed items that are right | real items found | wrong items per photo |
|---|---|---|---|---|
| first model (single tree, synthetic data) | — | 6% | 42% | ~8 |
| single tree + real data | 43% | 43% | 58% | 0.8 |
| balanced Random Forest | 61% | 59% | 56% | 0.2 |
| + copy-paste fridge scenes, 320 px regions, egg-row grouping | 60% | 48% | 70% | 0.5 |
| **+ door-strip / oversized-box filters (current)** | **60%** | **64%** | **61%** | **0.2** |
| &nbsp;&nbsp;↳ only the "sure" items (≥ 40%), shown straight under *You have* | | **87%** | 33% | 0.03 |

Everything between the 30% and 40% cut-offs is shown as a yes/no question ("Is this in your fridge?") and stays on the shopping list until the parent taps Yes.

Known weak spots: egg trays and cucumbers are often not found as regions at all; red peppers vs. tomatoes and bananas still get confused on bright studio-style photos. The biggest remaining gain would come from real, fully-boxed fridge-interior photos (Roboflow sets, `npm run fetch-data -- --roboflow`).

Check any photo from the terminal: `npm run try -- my-fridge.jpg [--list milk,eggs]` (writes `my-fridge-result.png`).

Commands: `npm run fetch-openimages` → `npm run train` → `npm run tune` → `npm run eval`.

## Project layout

```
server.js               zero-dependency static server (npm start)
public/index.html       the app
public/css/styles.css   design, animations, dark mode, responsive
public/js/app.js        UI logic
public/js/ml/           K-Means, Decision Tree, Apriori, features, detector, synth
public/models/          trained tree.json, rules.json, metrics.json
scripts/train.js        training pipeline
scripts/fetch-datasets.js
tests/ml.test.js
```
