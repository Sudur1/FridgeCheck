// FridgeCheck UI — glue between the page and the ML modules in ./ml
import { FridgeDetector, summarise } from './ml/detector.js';
import { recommend } from './ml/apriori.js';
import { composeFridge } from './ml/synth.js';
import { getItem, normalizeItem, isDetectable } from './ml/labels.js';

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const MAX_PHOTO = 900;

const QUICK = ['milk', 'eggs', 'bread', 'cheese', 'butter', 'yogurt', 'juice', 'apple', 'banana', 'orange', 'tomato', 'lettuce', 'carrot', 'broccoli', 'strawberry', 'grapes', 'meat', 'water', 'ketchup', 'jam', 'cereal', 'pasta'];

// ------------------------------------------------------------------ storage
const store = {
  get(key, fallback) {
    try { const v = localStorage.getItem(`fridgecheck:${key}`); return v ? JSON.parse(v) : fallback; } catch { return fallback; }
  },
  set(key, value) {
    try { localStorage.setItem(`fridgecheck:${key}`, JSON.stringify(value)); } catch { /* private mode: ignore */ }
  },
};

const state = {
  list: store.get('list', ['milk', 'eggs', 'bread', 'cheese', 'apple', 'banana']),
  have: {},          // id -> count
  maybe: {},         // id -> count, low-confidence finds the parent must confirm
  detections: [],
  extras: [],        // suggestions the user added
  checked: new Set(),
  model: null,
  rules: [],
  analysis: null,    // regions + features of the last photo (to learn from corrections)
  photo: null,
  manual: new Set(), // items the parent added by hand
  tapFor: null,      // item waiting for the parent to tap it in the photo
};

// ------------------------------------------------------------------ models
async function loadModels() {
  try {
    const [tree, rules, metrics, settings] = await Promise.all([
      fetch('models/tree.json').then((r) => r.json()),
      fetch('models/rules.json').then((r) => r.json()),
      fetch('models/metrics.json').then((r) => r.json()).catch(() => null),
      fetch('models/detector.json').then((r) => (r.ok ? r.json() : null)).catch(() => null),
    ]);
    // thresholds tuned on real held-out photos by `npm run tune`
    state.model = new FridgeDetector(tree, settings ? { smoothing: settings.smoothing, minConfidence: settings.minConfidence, sureConfidence: settings.sureConfidence, tta: settings.tta, listRescue: settings.listRescue } : {});
    state.rules = rules.rules;
    state.model.setPersonal(store.get('corrections', []));
    updateTeachLine();
    if (metrics) {
      $('#modelStats').textContent =
        (metrics.model === 'random-forest' ? `Model: Random Forest of ${metrics.trees} decision trees` : `Model: Decision Tree with ${metrics.leaves} leaves`) + `, trained on ${metrics.samples.toLocaleString()} examples` +
        (metrics.realSamples ? ` (${metrics.realSamples.toLocaleString()} real photos)` : '') +
        ` · ${((metrics.realHeldOutAccuracy ?? metrics.heldOutAccuracy) * 100).toFixed(0)}% of real test photo regions labelled right · ${metrics.rules.toLocaleString()} shopping rules from ${metrics.baskets.toLocaleString()} baskets.`;
    }
  } catch (e) {
    console.error(e);
    toast('Could not load the model. Run "npm run train" and refresh.');
  }
}

// ------------------------------------------------------------------ navigation
const ORDER = ['list', 'photo', 'scan', 'results'];
function goTo(step) {
  $$('[data-panel]').forEach((p) => (p.hidden = p.dataset.panel !== step));
  const idx = { list: 0, photo: 1, scan: 1, results: 2 }[step];
  $$('.stepper li').forEach((li, i) => {
    li.classList.toggle('active', i === idx);
    li.classList.toggle('done', i < idx);
  });
  if (ORDER.includes(step)) window.scrollTo({ top: 0, behavior: 'smooth' });
}

// ------------------------------------------------------------------ step 1: list
function saveList() {
  store.set('list', state.list);
}

function renderQuick() {
  const wrap = $('#quickPicks');
  wrap.innerHTML = '';
  QUICK.forEach((id, i) => {
    const it = getItem(id);
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'pick';
    b.style.setProperty('--i', i);
    b.setAttribute('aria-pressed', state.list.includes(id));
    b.innerHTML = `<span class="em" aria-hidden="true">${it.emoji}</span>${it.name}`;
    b.addEventListener('click', () => {
      toggleListItem(id);
      b.setAttribute('aria-pressed', state.list.includes(id));
    });
    wrap.appendChild(b);
  });
}

function toggleListItem(id) {
  if (state.list.includes(id)) state.list = state.list.filter((x) => x !== id);
  else state.list.push(id);
  saveList();
  renderList();
}

function chip(id, { qty, onRemove, tag } = {}) {
  const it = getItem(id);
  const li = document.createElement('li');
  li.className = 'chip';
  li.innerHTML = `<span class="em" aria-hidden="true">${it.emoji}</span><span>${escapeHtml(it.name)}</span>` +
    (qty > 1 ? `<span class="qty">×${qty}</span>` : '') +
    (tag ? `<span class="tag">${tag}</span>` : '');
  if (onRemove) {
    const x = document.createElement('button');
    x.className = 'x';
    x.type = 'button';
    x.setAttribute('aria-label', `Remove ${it.name}`);
    x.textContent = '✕';
    x.addEventListener('click', () => {
      li.classList.add('leaving');
      setTimeout(onRemove, 220);
    });
    li.appendChild(x);
  }
  return li;
}

function renderList() {
  const ul = $('#myList');
  ul.innerHTML = '';
  state.list.forEach((id) => ul.appendChild(chip(id, { onRemove: () => { toggleListItem(id); syncQuick(); } })));
  $('#listCount').textContent = state.list.length;
  $('#emptyHint').hidden = state.list.length > 0;
  $('#clearList').hidden = state.list.length === 0;
}

function syncQuick() {
  $$('#quickPicks .pick').forEach((b, i) => b.setAttribute('aria-pressed', state.list.includes(QUICK[i])));
}

// ------------------------------------------------------------------ step 2: photo
function readFile(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => resolve({ img, url });
    img.onerror = () => reject(new Error('That file does not look like a photo.'));
    img.src = url;
  });
}

function toImageData(source, w, h) {
  const s = Math.min(1, MAX_PHOTO / Math.max(w, h));
  const cw = Math.round(w * s), ch = Math.round(h * s);
  const c = $('#work');
  c.width = cw; c.height = ch;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(source, 0, 0, cw, ch);
  const data = ctx.getImageData(0, 0, cw, ch);
  return { width: cw, height: ch, data: data.data, url: c.toDataURL('image/jpeg', 0.88) };
}

async function handleFile(file) {
  if (!file) return;
  if (!file.type.startsWith('image/')) return toast('Please choose a photo 📷');
  try {
    const { img, url } = await readFile(file);
    const photo = toImageData(img, img.naturalWidth, img.naturalHeight);
    URL.revokeObjectURL(url);
    scan(photo);
  } catch (e) {
    toast(e.message);
  }
}

function sampleFridge() {
  const seed = Math.floor(Math.random() * 1e6);
  const want = ['milk', 'eggs', 'cheese', 'apple', 'juice', 'yogurt', 'tomato', 'banana', 'ketchup', 'butter', 'grapes', 'water', 'lettuce', 'jam'];
  const items = want.sort(() => Math.random() - 0.5);
  items.unshift('milk', 'eggs');
  const { img } = composeFridge(seed, { width: 600, height: 800, items: [...new Set(items)] });
  const c = $('#work');
  c.width = img.width; c.height = img.height;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.putImageData(new ImageData(img.data, img.width, img.height), 0, 0);
  scan({ width: img.width, height: img.height, data: img.data, url: c.toDataURL('image/jpeg', 0.9) });
}

// ------------------------------------------------------------------ scanning
const STAGES = {
  segment: ['Finding colours…', 'K-Means is grouping the pixels into regions'],
  classify: ['Recognising items…', 'The Decision Tree is checking each region'],
  count: ['Counting eggs & cartons…', 'Almost done'],
  done: ['Done!', 'Making your list'],
};

async function scan(photo) {
  if (!state.model) await loadModels();
  if (!state.model) return;
  $('#scanImg').src = photo.url;
  $('#resultImg').src = photo.url;
  $('#scanBar').style.width = '4%';
  goTo('scan');
  const started = performance.now();
  try {
    const result = await state.model.detect(photo, (stage, p) => {
      const [t, s] = STAGES[stage] || STAGES.classify;
      $('#scanTitle').textContent = t;
      $('#scanSub').textContent = s;
      $('#scanBar').style.width = `${Math.round(p * 100)}%`;
    }, {
      // List mode: only look for what's on the family's list (much more accurate on real photos)
      allowed: state.list.filter(isDetectable).length ? state.list.filter(isDetectable) : undefined,
    });
    // let the scan animation breathe a little so it doesn't flash by
    const wait = 1600 - (performance.now() - started);
    if (wait > 0) await new Promise((r) => setTimeout(r, wait));
    state.analysis = result.analysis;
    state.photo = photo;
    state.manual = new Set();
    applyDetections(result.detections);
    state.extras = [];
    state.checked = new Set();
    state.photoSize = { w: photo.width, h: photo.height };
    const nSure = Object.keys(state.have).length, nAsk = Object.keys(state.maybe).length;
    $('#statLine').textContent = `${nSure} found${nAsk ? ` · ${nAsk} to check` : ''} · ${result.proposals} regions checked · ${(result.ms / 1000).toFixed(1)}s`;
    renderResults();
    goTo('results');
  } catch (e) {
    console.error(e);
    toast('Something went wrong reading that photo. Try another one.');
    goTo('photo');
  }
}

// ------------------------------------------------------------------ learning from the parent
// Every Yes / No / ✕ / tap becomes a labelled example (the region's features + the right
// answer). They are kept only in this browser (localStorage) and train a small personal
// Decision Tree, which overrides the big forest for regions that look like what was taught.
const MAX_CORRECTIONS = 300;

function applyDetections(dets) {
  state.detections = dets;
  // only confident finds count as "have"; the rest become yes/no questions
  const have = summarise(dets.filter((d) => d.sure));
  for (const id of state.manual) have[id] = have[id] || 1;
  state.have = have;
  state.maybe = summarise(dets.filter((d) => !d.sure && !state.have[d.label]));
}

function examplesFor(id, label) {
  if (!state.analysis) return [];
  return state.detections.filter((d) => d.label === id && d.idx != null).map((d) => ({ x: state.analysis.feats[d.idx], label }));
}

function teach(examples) {
  if (!examples.length || !state.model) return;
  // the newest answer about a spot replaces older answers about the same spot
  // (e.g. "No" earlier, "Yes" now), otherwise the old answer can still win
  const same = (a, b) => {
    let d = 0;
    for (let j = 0; j < 103; j++) d += Math.abs(a[j] - b[j]) / (Math.abs(a[j]) + Math.abs(b[j]) + 1e-6);
    return d / 103 < 0.03;
  };
  const kept = store.get('corrections', []).filter((old) => !examples.some((e) => same(old.x, e.x)));
  const all = [...kept, ...examples].slice(-MAX_CORRECTIONS);
  store.set('corrections', all);
  state.model.setPersonal(all);
  updateTeachLine();
}

function updateTeachLine() {
  const n = store.get('corrections', []).length;
  $('#teachLine').textContent = n
    ? `FridgeCheck has learned ${n} answer${n === 1 ? '' : 's'} about your fridge. They stay on this device.`
    : 'FridgeCheck learns from your Yes, No and ✕ answers. They stay on this device.';
  $('#forgetBtn').hidden = n === 0;
}

function allowedList() {
  const l = state.list.filter(isDetectable);
  return l.length ? l : undefined;
}

/** Re-decide the same photo with what the parent has taught so far (instant: no new K-Means). */
function recheck() {
  if (!state.analysis || !state.model) return;
  applyDetections(state.model.decide(state.analysis, state.photo, { allowed: allowedList() }));
  renderResults();
  const nSure = Object.keys(state.have).length, nAsk = Object.keys(state.maybe).length;
  $('#statLine').textContent = `${nSure} found${nAsk ? ` · ${nAsk} to check` : ''} · checked again with your answers`;
  toast('Checked again with what you taught it');
}

function startTap(id) {
  if (!state.analysis || !isDetectable(id)) return;
  state.tapFor = id;
  $('#photoWrap').classList.add('tapping');
  const hint = $('#tapHint');
  hint.textContent = `Tap the ${getItem(id).name.toLowerCase()} in the photo so FridgeCheck can learn it`;
  hint.hidden = false;
  $('#photoWrap').scrollIntoView({ behavior: 'smooth', block: 'center' });
}

function stopTap() {
  state.tapFor = null;
  $('#photoWrap').classList.remove('tapping');
  $('#tapHint').hidden = true;
}

function onPhotoTap(e) {
  if (!state.tapFor || !state.analysis) return;
  const img = $('#resultImg');
  const r = img.getBoundingClientRect();
  const px = ((e.clientX - r.left) / r.width) * state.photoSize.w;
  const py = ((e.clientY - r.top) / r.height) * state.photoSize.h;
  // smallest region (in the detector's working resolution) that contains the tap
  const s = state.analysis.scale, x = px * s, y = py * s;
  let best = -1;
  state.analysis.boxes.forEach((b, i) => {
    if (x < b.x || x > b.x + b.w || y < b.y || y > b.y + b.h) return;
    if (best < 0 || b.w * b.h < state.analysis.boxes[best].w * state.analysis.boxes[best].h) best = i;
  });
  const id = state.tapFor;
  stopTap();
  const dot = document.createElement('span');
  dot.className = 'tap-dot';
  dot.style.left = `${((e.clientX - r.left) / r.width) * 100}%`;
  dot.style.top = `${((e.clientY - r.top) / r.height) * 100}%`;
  $('#photoWrap').appendChild(dot);
  setTimeout(() => dot.remove(), 1200);
  if (best < 0) return toast("Couldn't find a region there — try tapping the middle of it");
  teach([{ x: state.analysis.feats[best], label: id }]);
  toast(`Got it — FridgeCheck will remember what ${getItem(id).name.toLowerCase()} look like`);
}

// ------------------------------------------------------------------ results
const PALETTE = ['#0f9d7a', '#ff8a3d', '#3b82f6', '#e5484d', '#8b5cf6', '#d97706', '#0891b2', '#db2777'];
const colorFor = (id) => PALETTE[[...id].reduce((a, c) => a + c.charCodeAt(0), 0) % PALETTE.length];

function renderBoxes() {
  const wrap = $('#boxes');
  wrap.innerHTML = '';
  const { w, h } = state.photoSize;
  state.detections.filter((d) => (d.sure && state.have[d.label]) || (!d.sure && state.maybe[d.label])).forEach((d, i) => {
    const it = getItem(d.label);
    const el = document.createElement('div');
    // ✓ = on your list and found (you have it); ? = maybe, answer the question
    el.className = 'box' + (d.sure ? ' have' : ' unsure');
    el.style.cssText = `left:${(d.box.x / w) * 100}%;top:${(d.box.y / h) * 100}%;width:${(d.box.w / w) * 100}%;height:${(d.box.h / h) * 100}%;--c:${d.sure ? 'var(--ok)' : colorFor(d.label)};--i:${i}`;
    el.innerHTML = `<span class="tagl"><span class="mark" aria-hidden="true">${d.sure ? '✓' : '?'}</span><span class="em">${it.emoji}</span><span class="nm">${escapeHtml(it.name)}${d.count > 1 ? ` ×${d.count}` : ''}</span><button type="button" class="box-x" aria-label="Wrong: this is not ${escapeHtml(it.name)}">✕</button></span>`;
    el.title = `${it.name} — ${(d.confidence * 100).toFixed(0)}% sure${d.helper ? ` (${d.helper} helper)` : ''}`;
    $('.box-x', el).addEventListener('click', (e) => {
      e.stopPropagation();
      removeOneBox(d, el);
    });
    wrap.appendChild(el);
  });
  requestAnimationFrame(layoutTags);
  // again once the pop-in animation (scale) has finished, so measurements are exact
  setTimeout(layoutTags, 600 + wrap.children.length * 90);
}

/**
 * Place every box label where it is fully inside the photo and does not cover another
 * label (so every ✕ stays tappable). Tries above, inside top, below, inside bottom,
 * each left- then right-aligned; sure items are placed first.
 */
function layoutTags() {
  const wrap = $('#photoWrap');
  if (!wrap) return;
  const W = wrap.getBoundingClientRect();
  if (!W.width) return;
  const unsure = (t) => (t.closest('.box').classList.contains('unsure') ? 1 : 0);
  const tags = $$('#boxes .box .tagl').sort((a, b) => unsure(a) - unsure(b));
  const placed = [];
  const positions = ['pos-above', 'pos-inside', 'pos-below', 'pos-bottom-inside'];
  const fits = (r) => r.left >= W.left && r.right <= W.right && r.top >= W.top && r.bottom <= W.bottom;
  const clash = (r) => placed.some((p) => r.left < p.right + 2 && r.right > p.left - 2 && r.top < p.bottom + 2 && r.bottom > p.top - 2);
  for (const t of tags) {
    let best = null;
    // full label first; if no free spot, a compact one (mark + icon + ✕, name hidden)
    for (const compact of [false, true]) {
      for (const pos of positions) {
        for (const right of [false, true]) {
          const cls = `tagl ${pos}${right ? ' align-right' : ''}${compact ? ' compact' : ''}`;
          t.className = cls;
          const r = t.getBoundingClientRect();
          if (fits(r) && !clash(r)) { best = { cls }; break; }
          if (!best && fits(r)) best = { cls, overlap: true }; // fallback: at least on the photo
        }
        if (best && !best.overlap) break;
      }
      if (best && !best.overlap) break;
    }
    if (best) t.className = best.cls;
    placed.push(t.getBoundingClientRect());
  }
}

/** Remove just this one box (e.g. the wrong one of two peppers) and learn that this spot is not that item. */
function removeOneBox(d, el) {
  if (d.idx != null && state.analysis) teach([{ x: state.analysis.feats[d.idx], label: 'background' }]);
  el.classList.add('leaving');
  setTimeout(() => {
    state.detections = state.detections.filter((o) => o !== d);
    const still = state.detections.filter((o) => o.label === d.label);
    const bucket = d.sure ? 'have' : 'maybe';
    const left = still.filter((o) => (bucket === 'have' ? o.sure : !o.sure)).reduce((a, o) => a + (o.count || 1), 0);
    if (left > 0) state[bucket][d.label] = left;
    else if (!(bucket === 'have' && state.manual.has(d.label))) delete state[bucket][d.label];
    renderResults();
    toast(`Removed. FridgeCheck will remember that spot is not ${getItem(d.label).name.toLowerCase()}`);
  }, 200);
}

function missingItems() {
  return state.list.filter((id) => !state.have[id] && !state.maybe[id]);
}

function renderMaybe() {
  const ids = Object.keys(state.maybe);
  const ul = $('#maybeList');
  ul.innerHTML = '';
  ids.forEach((id, i) => {
    const it = getItem(id);
    const li = document.createElement('li');
    li.className = 'ask-row';
    li.style.setProperty('--i', i);
    li.innerHTML = `<span class="em" aria-hidden="true">${it.emoji}</span><span class="name">${escapeHtml(it.name)}?</span>
      <span class="yn"><button type="button" class="yes" aria-label="Yes, I have ${escapeHtml(it.name)}">Yes</button><button type="button" class="no" aria-label="No ${escapeHtml(it.name)}">No</button></span>`;
    const answer = (yes) => {
      teach(examplesFor(id, yes ? id : 'background'));
      li.classList.add('leaving');
      setTimeout(() => {
        if (yes) {
          state.have[id] = state.maybe[id];
          // its boxes now count as found: show them with a ✓
          state.detections.forEach((d) => { if (d.label === id) d.sure = true; });
        } else {
          // "No": drop those boxes from the photo
          state.detections = state.detections.filter((d) => d.label !== id || d.sure);
        }
        delete state.maybe[id];
        renderResults();
      }, 220);
    };
    $('.yes', li).addEventListener('click', () => answer(true));
    $('.no', li).addEventListener('click', () => answer(false));
    ul.appendChild(li);
  });
  $('#maybeCount').textContent = ids.length;
  $('#maybeCard').hidden = ids.length === 0;
}

function renderResults() {
  renderBoxes();
  renderMaybe();
  // have
  const have = $('#haveList');
  have.innerHTML = '';
  const ids = Object.keys(state.have);
  ids.forEach((id) => have.appendChild(chip(id, {
    qty: state.have[id],
    onRemove: () => {
      // a wrong find: teach that this region is not that item (hand-added items teach nothing)
      if (!state.manual.has(id)) teach(examplesFor(id, 'background'));
      state.manual.delete(id);
      delete state.have[id];
      renderResults();
    },
  })));
  if (!ids.length) {
    const li = document.createElement('li');
    li.className = 'empty-hint';
    li.textContent = Object.keys(state.maybe).length
      ? 'Nothing for sure yet. Answer the questions below, or add items here.'
      : "We couldn't spot anything. Add items below, or try a brighter photo.";
    have.appendChild(li);
  }
  $('#haveCount').textContent = ids.length;

  // missing
  const missing = missingItems();
  const ml = $('#missList');
  ml.innerHTML = '';
  missing.forEach((id) => ml.appendChild(chip(id, { tag: isDetectable(id) ? '' : 'check pantry' })));
  $('#missCount').textContent = missing.length;
  $('#missEmpty').hidden = missing.length > 0;

  renderShop();
}

function shoppingList() {
  // unconfirmed "maybe" items are left off until the parent answers (No → added, Yes → not needed)
  return [...new Set([...missingItems(), ...state.extras])].filter((id) => !state.have[id] && !state.maybe[id]);
}

function renderShop() {
  const items = shoppingList();
  const ul = $('#shopList');
  ul.innerHTML = '';
  items.forEach((id, i) => {
    const it = getItem(id);
    const li = document.createElement('li');
    const label = document.createElement('label');
    label.className = 'check' + (state.checked.has(id) ? ' done' : '');
    label.style.setProperty('--i', i);
    const extra = state.extras.includes(id);
    label.innerHTML = `<input type="checkbox" ${state.checked.has(id) ? 'checked' : ''} />
      <span class="box-ic" aria-hidden="true">✓</span>
      <span class="em" aria-hidden="true">${it.emoji}</span>
      <span class="name">${escapeHtml(it.name)}${extra ? '<span class="why">suggested</span>' : ''}</span>`;
    const input = $('input', label);
    input.addEventListener('change', () => {
      if (input.checked) state.checked.add(id); else state.checked.delete(id);
      label.classList.toggle('done', input.checked);
      updateProgress();
      if (input.checked && state.checked.size === shoppingList().length) celebrate();
    });
    li.appendChild(label);
    ul.appendChild(li);
  });
  $('#shopEmpty').hidden = items.length > 0;
  updateProgress();
  renderSuggestions();
}

function updateProgress() {
  const total = shoppingList().length;
  $('#shopProgress').textContent = total ? `${[...state.checked].filter((id) => shoppingList().includes(id)).length} of ${total} in cart` : '';
}

function renderSuggestions() {
  const basket = [...new Set([...state.list, ...Object.keys(state.have), ...state.extras])];
  const recs = recommend(basket, state.rules, { limit: 5, exclude: Object.keys(state.have) });
  const box = $('#suggestBox');
  const ul = $('#suggestList');
  ul.innerHTML = '';
  box.hidden = recs.length === 0;
  recs.forEach((r, i) => {
    const it = getItem(r.item);
    const li = document.createElement('li');
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'sugg';
    b.style.setProperty('--i', i);
    const because = r.because.map((x) => getItem(x).name.toLowerCase()).join(' + ');
    b.innerHTML = `<span class="plus" aria-hidden="true">+</span>${it.emoji} ${escapeHtml(it.name)} <small>with ${escapeHtml(because)} · ${(r.confidence * 100).toFixed(0)}%</small>`;
    b.setAttribute('aria-label', `Add ${it.name} to shopping list`);
    b.addEventListener('click', () => {
      state.extras.push(r.item);
      toast(`${it.emoji} ${it.name} added`);
      renderShop();
    });
    li.appendChild(b);
    ul.appendChild(li);
  });
}

function listText() {
  const items = shoppingList();
  if (!items.length) return 'FridgeCheck: nothing to buy today! 🎉';
  return `🛒 Shopping list (FridgeCheck)\n\n${items.map((id) => `☐ ${getItem(id).emoji} ${getItem(id).name}`).join('\n')}`;
}

async function copyList() {
  try {
    await navigator.clipboard.writeText(listText());
    toast('List copied 📋');
  } catch {
    toast('Could not copy — try Print instead');
  }
}

async function shareList() {
  if (navigator.share) {
    try { await navigator.share({ title: 'Shopping list', text: listText() }); } catch { /* cancelled */ }
  } else copyList();
}

// ------------------------------------------------------------------ helpers
let toastTimer;
function toast(msg) {
  const t = $('#toast');
  t.textContent = msg;
  t.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove('show'), 2400);
}

function celebrate() {
  toast('All done! Great shopping 🎉');
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  const em = ['🎉', '🥕', '🍎', '🥛', '🧀', '✨', '🍌'];
  for (let i = 0; i < 26; i++) {
    const s = document.createElement('span');
    s.className = 'confetti';
    s.textContent = em[i % em.length];
    s.style.left = `${Math.random() * 100}vw`;
    s.style.animationDuration = `${1.6 + Math.random() * 1.6}s`;
    s.style.animationDelay = `${Math.random() * 0.4}s`;
    document.body.appendChild(s);
    setTimeout(() => s.remove(), 3800);
  }
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

// ------------------------------------------------------------------ wiring
function init() {
  renderQuick();
  renderList();
  loadModels();

  $('#addForm').addEventListener('submit', (e) => {
    e.preventDefault();
    const input = $('#addInput');
    const id = normalizeItem(input.value);
    if (!id) return;
    if (!state.list.includes(id)) { state.list.push(id); saveList(); renderList(); syncQuick(); }
    else toast(`${getItem(id).name} is already on your list`);
    input.value = '';
    input.focus();
  });
  $('#clearList').addEventListener('click', () => { state.list = []; saveList(); renderList(); syncQuick(); });
  $('#toPhoto').addEventListener('click', () => {
    if (!state.list.length) toast('Tip: add a few items so we can tell you what\'s missing');
    goTo('photo');
  });
  $$('[data-goto]').forEach((b) => b.addEventListener('click', (e) => { e.preventDefault(); goTo(b.dataset.goto); }));
  $$('[data-scroll]').forEach((b) => b.addEventListener('click', () => $(`#${b.dataset.scroll}`).scrollIntoView({ behavior: 'smooth' })));

  $('#fileInput').addEventListener('change', (e) => { handleFile(e.target.files[0]); e.target.value = ''; });
  $('#galleryInput').addEventListener('change', (e) => { handleFile(e.target.files[0]); e.target.value = ''; });
  $('#sampleBtn').addEventListener('click', sampleFridge);

  const dz = $('#dropzone');
  ['dragenter', 'dragover'].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add('drag'); }));
  ['dragleave', 'drop'].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove('drag'); }));
  dz.addEventListener('drop', (e) => handleFile(e.dataTransfer.files[0]));

  $('#toggleBoxes').addEventListener('change', (e) => $('#boxes').classList.toggle('off', !e.target.checked));
  $('#addHaveForm').addEventListener('submit', (e) => {
    e.preventDefault();
    const input = $('#addHaveInput');
    const id = normalizeItem(input.value);
    if (!id) return;
    state.have[id] = (state.have[id] || 0) + 1;
    state.manual.add(id);
    delete state.maybe[id];
    input.value = '';
    renderResults();
    // a missed item: ask the parent to point at it so it can be learned
    startTap(id);
  });
  $('#copyBtn').addEventListener('click', copyList);
  $('#shareBtn').addEventListener('click', shareList);
  $('#printBtn').addEventListener('click', () => window.print());
  $('#restartBtn').addEventListener('click', () => goTo('photo'));
  $('#recheckBtn').addEventListener('click', recheck);
  $('#resultImg').addEventListener('load', () => requestAnimationFrame(layoutTags));
  window.addEventListener('resize', () => requestAnimationFrame(layoutTags));
  $('#photoWrap').addEventListener('click', onPhotoTap);
  $('#forgetBtn').addEventListener('click', () => {
    if (!confirm('Forget everything FridgeCheck learned from your answers on this device?')) return;
    store.set('corrections', []);
    state.model?.setPersonal([]);
    updateTeachLine();
    toast('Forgotten. FridgeCheck is back to its original model.');
  });
}

init();
