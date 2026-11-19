// The item catalog: every class the Decision Tree can recognise, plus
// common groceries that are only used for the shopping list / Apriori.

export const DETECTABLE = [
  { id: 'milk', name: 'Milk', emoji: '🥛', aliases: ['milk carton', 'whole milk', 'skim milk', 'oat milk', 'soy milk', 'milk jug', 'sour milk', 'leche'] },
  { id: 'eggs', name: 'Eggs', emoji: '🥚', aliases: ['egg', 'egg tray', 'egg carton', 'dozen eggs', 'a dozen eggs', 'huevo', 'huevos', 'eggtray'] },
  { id: 'cheese', name: 'Cheese', emoji: '🧀', aliases: ['cheddar', 'cheese block', 'sliced cheese', 'hard cheese', 'soft cheese', 'queso', 'chesse', 'goat cheese', 'feta cheese', 'fete cheese', 'cheeseslices', 'shreddedcheese'] },
  { id: 'butter', name: 'Butter', emoji: '🧈', aliases: ['margarine', 'butter milk', 'mantequilla'] },
  { id: 'yogurt', name: 'Yogurt', emoji: '🍶', aliases: ['yoghurt', 'yogurt cup', 'soyghurt', 'oatghurt', 'sour cream', 'cream', 'yogur', 'kefir', 'heavy cream', 'fresh cream'] },
  { id: 'juice', name: 'Juice', emoji: '🧃', aliases: ['orange juice', 'apple juice', 'fruit juice', 'mandarin morning'] },
  { id: 'water', name: 'Water', emoji: '💧', aliases: ['bottled water', 'water bottle', 'mineral water'] },
  { id: 'soda', name: 'Soda', emoji: '🥤', aliases: ['soft drink', 'cola', 'can', 'soda can', 'bottled beer', 'canned beer', 'refresco', 'cold drinks', 'softdrinks', 'energy drinks'] },
  { id: 'apple', name: 'Apples', emoji: '🍎', aliases: ['apples', 'red apple', 'green apple', 'pip fruit'] },
  { id: 'orange', name: 'Oranges', emoji: '🍊', aliases: ['oranges', 'mandarin', 'citrus', 'satsuma', 'clementine', 'citrus fruit'] },
  { id: 'banana', name: 'Bananas', emoji: '🍌', aliases: ['bananas', 'platano', 'platanos', 'bannana'] },
  { id: 'tomato', name: 'Tomatoes', emoji: '🍅', aliases: ['tomatoes', 'cherry tomatoes', 'tomate', 'toamto'] },
  { id: 'lettuce', name: 'Lettuce', emoji: '🥬', aliases: ['salad', 'spinach', 'greens', 'cabbage', 'leafy greens', 'spinch', 'spinacch', 'green leaves'] },
  { id: 'carrot', name: 'Carrots', emoji: '🥕', aliases: ['carrots', 'root vegetables', 'zanahoria', 'carrrot'] },
  { id: 'broccoli', name: 'Broccoli', emoji: '🥦', aliases: ['broccolli'] },
  { id: 'cucumber', name: 'Cucumbers', emoji: '🥒', aliases: ['cucumbers', 'zucchini', 'courgette', 'zucchinis', 'calabacin'] },
  { id: 'pepper', name: 'Bell peppers', emoji: '🫑', aliases: ['bell pepper', 'peppers', 'capsicum', 'pimiento', 'bellpepper', 'bel pepp', 'bel peppers', 'bell pe'] },
  { id: 'lemon', name: 'Lemons', emoji: '🍋', aliases: ['lemons', 'lime', 'limes'] },
  { id: 'grapes', name: 'Grapes', emoji: '🍇', aliases: ['grape'] },
  { id: 'strawberry', name: 'Strawberries', emoji: '🍓', aliases: ['strawberries', 'berries', 'berry'] },
  { id: 'meat', name: 'Meat', emoji: '🥩', aliases: ['chicken', 'beef', 'pork', 'ground beef', 'mince', 'sausage', 'ham', 'meat', 'fish', 'carne', 'bacon', 'salmon', 'chicken breast', 'chickenbreast', 'shrimp'] },
  { id: 'bread', name: 'Bread', emoji: '🍞', aliases: ['loaf', 'toast', 'brown bread', 'white bread', 'rolls/buns'] },
  { id: 'ketchup', name: 'Ketchup', emoji: '🥫', aliases: ['tomato sauce', 'sauce', 'condiments'] },
  { id: 'jam', name: 'Jam', emoji: '🍯', aliases: ['jelly', 'honey', 'jar', 'spread'] },
  { id: 'leftovers', name: 'Leftovers', emoji: '🍱', aliases: ['container', 'food container', 'tupperware'] },
];

/** Non-item class used to teach the tree what empty fridge looks like. */
export const BACKGROUND = 'background';

export const CLASSES = [...DETECTABLE.map((d) => d.id), BACKGROUND];

/** Things families buy that you cannot see inside a fridge (used for lists + Apriori). */
export const PANTRY = [
  { id: 'cereal', name: 'Cereal', emoji: '🥣', aliases: [] },
  { id: 'pasta', name: 'Pasta', emoji: '🍝', aliases: ['spaghetti', 'noodles'] },
  { id: 'rice', name: 'Rice', emoji: '🍚', aliases: [] },
  { id: 'flour', name: 'Flour', emoji: '🌾', aliases: [] },
  { id: 'sugar', name: 'Sugar', emoji: '🍬', aliases: [] },
  { id: 'coffee', name: 'Coffee', emoji: '☕', aliases: [] },
  { id: 'tea', name: 'Tea', emoji: '🫖', aliases: [] },
  { id: 'chips', name: 'Chips', emoji: '🥔', aliases: ['crisps'] },
  { id: 'cookies', name: 'Cookies', emoji: '🍪', aliases: ['biscuits', 'candy', 'chocolate'] },
  { id: 'tortillas', name: 'Tortillas', emoji: '🌮', aliases: ['taco shells', 'wraps'] },
  { id: 'onion', name: 'Onions', emoji: '🧅', aliases: ['onions'] },
  { id: 'potato', name: 'Potatoes', emoji: '🥔', aliases: ['potatoes'] },
  { id: 'oil', name: 'Cooking oil', emoji: '🫒', aliases: ['oil', 'olive oil', 'oil/vinegar'] },
  { id: 'peanutbutter', name: 'Peanut butter', emoji: '🥜', aliases: ['nuts'] },
  { id: 'diapers', name: 'Diapers', emoji: '🧷', aliases: ['nappies'] },
];

export const ALL_ITEMS = [...DETECTABLE, ...PANTRY];
const BY_ID = new Map(ALL_ITEMS.map((i) => [i.id, i]));

export function getItem(id) {
  return BY_ID.get(id) || { id, name: titleCase(id), emoji: '🛒', aliases: [], custom: true };
}

export function isDetectable(id) {
  return DETECTABLE.some((d) => d.id === id);
}

function titleCase(s) {
  return String(s).replace(/\b\w/g, (c) => c.toUpperCase());
}

function clean(s) {
  return String(s)
    .toLowerCase()
    .normalize('NFD').replace(/[\u0300-\u036f]/g, '') // calabacín -> calabacin
    .replace(/[^a-z\s/]/g, ' ')
    .replace(/\b(a|an|some|the|of|pack|packs|box|bag|bottle|bottles|carton|cartons|dozen|\d+)\b/g, (m) => (m === 'carton' || m === 'dozen' ? m : ' '))
    .replace(/\s+/g, ' ')
    .trim();
}

/**
 * Map free text ("a dozen eggs", "Oranges", "yoghurt") to a catalog id.
 * Falls back to a custom slug so anything can live on the list.
 */
export function normalizeItem(text) {
  const raw = String(text).toLowerCase().trim();
  const t = clean(text);
  if (!t) return null;
  for (const item of ALL_ITEMS) {
    const names = [item.id, item.name.toLowerCase(), ...item.aliases];
    if (names.includes(raw) || names.includes(t)) return item.id;
  }
  // Phrase containment with singular/plural tolerance ("organic whole milk" -> milk).
  // The head noun is usually last, so the match that ends LATEST wins
  // ("orange juice" -> juice, "green bell pepper" -> pepper), then the longest.
  const stem = (w) => w.replace(/(es|s)$/, '');
  const words = t.split(' ').map(stem);
  let best = null;
  for (const item of ALL_ITEMS) {
    for (const n of [item.id, item.name.toLowerCase(), ...item.aliases]) {
      const nw = n.split(/\s+/).map(stem);
      for (let i = 0; i + nw.length <= words.length; i++) {
        if (!nw.every((w, j) => words[i + j] === w)) continue;
        const end = i + nw.length, len = nw.length;
        if (!best || end > best.end || (end === best.end && len > best.len)) best = { id: item.id, end, len };
      }
    }
  }
  return best ? best.id : t.replace(/\s+/g, '-');
}
