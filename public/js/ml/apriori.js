// Apriori: frequent itemset mining + association rules.
// Learns "families who buy pasta also buy tomato sauce" from shopping baskets.

const key = (items) => items.join('|');

/**
 * @param {string[][]} transactions baskets of item ids
 * @param {{minSupport?: number, minConfidence?: number, maxLen?: number}} opts
 */
export function apriori(transactions, { minSupport = 0.02, minConfidence = 0.3, maxLen = 3 } = {}) {
  const N = transactions.length;
  const baskets = transactions.map((t) => new Set(t));
  const minCount = Math.ceil(minSupport * N);
  const support = new Map(); // key -> count

  // L1
  const c1 = new Map();
  for (const b of baskets) for (const it of b) c1.set(it, (c1.get(it) || 0) + 1);
  let level = [...c1.entries()].filter(([, c]) => c >= minCount).map(([it]) => [it]).sort();
  for (const [it, c] of c1) if (c >= minCount) support.set(it, c);

  const frequent = [...level];
  for (let k = 2; k <= maxLen && level.length; k++) {
    // candidate generation: join itemsets sharing their first k-2 items
    const prev = new Set(level.map(key));
    const candidates = [];
    for (let i = 0; i < level.length; i++) {
      for (let j = i + 1; j < level.length; j++) {
        const a = level[i], b = level[j];
        if (key(a.slice(0, -1)) !== key(b.slice(0, -1))) continue;
        const cand = [...a, b[b.length - 1]].sort();
        // prune: every (k-1)-subset must be frequent
        let ok = true;
        for (let s = 0; s < cand.length && ok; s++) {
          const sub = cand.filter((_, x) => x !== s);
          if (!prev.has(key(sub))) ok = false;
        }
        if (ok) candidates.push(cand);
      }
    }
    // count
    const counts = new Map();
    for (const b of baskets) {
      if (b.size < k) continue;
      for (const c of candidates) if (c.every((it) => b.has(it))) counts.set(key(c), (counts.get(key(c)) || 0) + 1);
    }
    level = candidates.filter((c) => (counts.get(key(c)) || 0) >= minCount);
    for (const c of level) support.set(key(c), counts.get(key(c)));
    frequent.push(...level);
  }

  // rules: X -> y (single consequent keeps rules readable for parents)
  const rules = [];
  for (const set of frequent) {
    if (set.length < 2) continue;
    const sCount = support.get(key(set));
    for (const y of set) {
      const X = set.filter((it) => it !== y);
      const xCount = support.get(key(X));
      if (!xCount) continue;
      const confidence = sCount / xCount;
      if (confidence < minConfidence) continue;
      const lift = confidence / (support.get(y) / N);
      rules.push({ if: X, then: y, support: +(sCount / N).toFixed(4), confidence: +confidence.toFixed(3), lift: +lift.toFixed(2) });
    }
  }
  rules.sort((a, b) => b.lift * b.confidence - a.lift * a.confidence);
  return {
    transactions: N,
    itemsets: frequent.map((s) => ({ items: s, support: +(support.get(key(s)) / N).toFixed(4) })),
    rules,
  };
}

/**
 * Suggest extra items for a basket using learned rules.
 * @param {string[]} basket current list
 * @param {{if:string[],then:string,confidence:number,lift:number}[]} rules
 */
export function recommend(basket, rules, { limit = 4, exclude = [] } = {}) {
  const have = new Set(basket);
  const skip = new Set([...basket, ...exclude]);
  const best = new Map();
  for (const r of rules) {
    if (skip.has(r.then) || r.lift < 1.05) continue;
    if (!r.if.every((it) => have.has(it))) continue;
    const score = r.confidence * r.lift * (1 + 0.15 * (r.if.length - 1));
    const cur = best.get(r.then);
    if (!cur || score > cur.score) best.set(r.then, { item: r.then, because: r.if, confidence: r.confidence, lift: r.lift, score });
  }
  return [...best.values()].sort((a, b) => b.score - a.score).slice(0, limit);
}
