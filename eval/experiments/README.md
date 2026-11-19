# Experiments

Each folder is one model version, scored on the same held-out test photos
(`eval/fridge-test`, fridge interiors, 151 photos, never used for training or tuning).

| # | Folder | What changed |
|---|---|---|
| 1 | 1-baseline | Previous model (hand-crafted features, Random Forest) |
| 2 | 2-visual-words | + Roboflow fridge photos, K-Means visual words, hard-negative mining |
| 3 | 3-polygon-labels | + outline-labelled egg-tray and home-fridge photos (current, live) |

Regenerate the thesis report with `npm run report`.
