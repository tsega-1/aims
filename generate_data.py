#!/usr/bin/env python3
"""generate_data.py — synthetic data generator for a 'Made in Rwanda'
content-based product recommender.

Writes three CSVs to the current directory (or --outdir):
  - catalog.csv    (400 products)
  - queries.csv    (120 multilingual queries with ground-truth matches)
  - click_log.csv  (5000 click events, position-bias × relevance model)

Deterministic given --seed (default 42). Depends only on numpy + pandas.

Usage:
    python generate_data.py
    python generate_data.py --seed 7 --outdir ./data
"""

import argparse
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd


# =====================================================================
# Vocabulary — Rwandan districts, category-appropriate materials/items,
# colors, adjectives, artisan-name components.
# =====================================================================

DISTRICTS = [
    # Kigali
    "Nyarugenge", "Gasabo", "Kicukiro",
    # Northern
    "Musanze", "Gakenke", "Rulindo", "Burera", "Gicumbi",
    # Southern
    "Huye", "Nyanza", "Muhanga", "Kamonyi", "Gisagara",
    "Nyamagabe", "Nyaruguru", "Ruhango",
    # Western
    "Rubavu", "Rusizi", "Karongi", "Rutsiro", "Nyabihu",
    "Ngororero", "Nyamasheke",
    # Eastern
    "Nyagatare", "Rwamagana", "Kayonza", "Kirehe", "Ngoma", "Bugesera",
]

CATEGORIES = {
    "apparel": {
        "price_range": (5_000, 40_000),
        "materials": ["kitenge", "cotton", "linen", "wool blend",
                      "imigongo-print fabric"],
        "items": ["dress", "shirt", "kitenge wrap", "scarf", "headwrap",
                  "poncho", "jacket", "skirt", "shawl"],
    },
    "leather": {
        "price_range": (8_000, 80_000),
        "materials": ["cowhide", "goatskin", "suede",
                      "full-grain leather", "vegetable-tanned leather"],
        "items": ["sandal", "belt", "wallet", "crossbody bag", "satchel",
                  "tote", "journal cover", "keyring", "pouch", "backpack"],
    },
    "basketry": {
        "price_range": (3_000, 25_000),
        "materials": ["sisal", "sweetgrass", "banana fiber", "papyrus",
                      "raffia"],
        "items": ["agaseke basket", "tray", "bowl", "wall plate",
                  "lidded basket", "storage basket", "coaster set",
                  "plant holder", "serving basket"],
    },
    "jewellery": {
        "price_range": (2_000, 50_000),
        "materials": ["brass", "copper", "cow horn",
                      "recycled paper beads", "bone", "wood beads"],
        "items": ["necklace", "earrings", "bangle", "cuff", "ring",
                  "pendant", "bead bracelet", "anklet", "choker"],
    },
    "home-decor": {
        "price_range": (5_000, 100_000),
        "materials": ["cowhide", "soapstone", "clay", "sisal",
                      "carved wood", "woven fiber"],
        "items": ["imigongo panel", "cowhide rug", "soapstone bowl",
                  "wooden stool", "cushion cover", "tapestry",
                  "table lamp", "wall mask", "candle holder"],
    },
}

# 3-letter prefix used in SKUs
CAT_CODE = {"apparel": "APP", "leather": "LTH", "basketry": "BSK",
            "jewellery": "JWL", "home-decor": "HDC"}

COLORS_EN = ["black", "tan", "brown", "natural", "ivory", "burgundy",
             "forest green", "navy", "emerald", "ochre", "sand", "charcoal"]

ADJECTIVES = ["Handwoven", "Hand-stitched", "Artisan", "Heritage",
              "Traditional", "Contemporary", "Minimalist",
              "Classic", "Rustic", "Refined"]

# Rwandan-style individual first names + cooperative-style words
FIRST_NAMES = ["Mukamana", "Uwimana", "Nyirahabimana", "Mukeshimana",
               "Ingabire", "Nshimiyimana", "Habimana", "Nkurunziza",
               "Niyonzima", "Umuhoza", "Uwase", "Mugabo", "Byukusenge",
               "Rwigema", "Kayitesi", "Murenzi", "Gatete", "Nsanzimana",
               "Iradukunda", "Kamanzi", "Mutoni", "Cyusa"]

COOP_WORDS = ["Inzozi", "Ubumwe", "Urumuri", "Imvura", "Urugo",
              "Icyerekezo", "Agaciro", "Amata", "Nziza", "Turikumwe",
              "Muhazi", "Umurage"]

COOP_SUFFIXES = ["Leather Works", "Weavers", "Crafts", "Collective",
                 "Coop", "Artisans", "Studio", "Designs", "Makers",
                 "Workshop"]

# French translations (partial dictionaries — unknown keys fall back to EN).
FR_COLORS = {
    "black": "noir", "tan": "beige", "brown": "marron",
    "natural": "naturel", "ivory": "ivoire", "burgundy": "bordeaux",
    "forest green": "vert forêt", "navy": "bleu marine",
    "emerald": "émeraude", "ochre": "ocre", "sand": "sable",
    "charcoal": "anthracite",
}

FR_ITEMS = {
    "dress": "robe", "shirt": "chemise", "scarf": "foulard",
    "headwrap": "turban", "poncho": "poncho", "jacket": "veste",
    "skirt": "jupe", "shawl": "châle", "kitenge wrap": "paréo kitenge",
    "sandal": "sandale", "belt": "ceinture", "wallet": "portefeuille",
    "crossbody bag": "sac bandoulière", "satchel": "sacoche",
    "tote": "tote", "journal cover": "couverture de carnet",
    "keyring": "porte-clés", "pouch": "pochette",
    "backpack": "sac à dos",
    "agaseke basket": "panier agaseke", "tray": "plateau", "bowl": "bol",
    "wall plate": "assiette murale", "lidded basket": "panier à couvercle",
    "storage basket": "panier de rangement", "coaster set": "sous-verres",
    "plant holder": "cache-pot", "serving basket": "panier de service",
    "necklace": "collier", "earrings": "boucles d'oreilles",
    "bangle": "bracelet", "cuff": "manchette", "ring": "bague",
    "pendant": "pendentif", "bead bracelet": "bracelet en perles",
    "anklet": "bracelet de cheville", "choker": "ras-de-cou",
    "imigongo panel": "panneau imigongo",
    "cowhide rug": "tapis en peau de vache",
    "soapstone bowl": "bol en stéatite",
    "wooden stool": "tabouret en bois",
    "cushion cover": "housse de coussin", "tapestry": "tapisserie",
    "table lamp": "lampe de table", "wall mask": "masque mural",
    "candle holder": "bougeoir",
}

FR_MATERIALS = {
    "cowhide": "peau de vache", "goatskin": "peau de chèvre",
    "suede": "daim", "full-grain leather": "cuir pleine fleur",
    "vegetable-tanned leather": "cuir tanné végétal",
    "sisal": "sisal", "sweetgrass": "foin d'odeur",
    "banana fiber": "fibre de bananier", "papyrus": "papyrus",
    "raffia": "raphia", "kitenge": "kitenge",
    "cotton": "coton", "linen": "lin",
    "wool blend": "mélange de laine",
    "imigongo-print fabric": "tissu imigongo",
    "brass": "laiton", "copper": "cuivre", "cow horn": "corne de vache",
    "recycled paper beads": "perles en papier recyclé",
    "bone": "os", "wood beads": "perles en bois",
    "soapstone": "stéatite", "clay": "argile",
    "carved wood": "bois sculpté", "woven fiber": "fibre tissée",
}

FR_CATEGORIES = {
    "apparel": "vêtement", "leather": "cuir", "basketry": "vannerie",
    "jewellery": "bijou", "home-decor": "décoration",
}

PERSON_EN = ["mom", "wife", "sister", "friend", "husband", "dad", "teacher"]
PERSON_FR = ["mère", "femme", "soeur", "amie", "mari", "père"]
OCCASION_EN = ["wedding", "birthday", "anniversary", "housewarming",
               "graduation"]
OCCASION_FR = ["mariage", "anniversaire", "noël",
               "pendaison de crémaillère"]


# =====================================================================
# Small helpers
# =====================================================================

def pick(rng, seq):
    """Pick one element from a sequence using integer indexing (avoids
    numpy casting surprises when seq contains strings/tuples)."""
    return seq[int(rng.integers(0, len(seq)))]


def sample_without_replacement(rng, seq, n):
    """Sample `n` elements from `seq` without replacement. Returns a list."""
    n = min(n, len(seq))
    if n <= 0:
        return []
    idxs = rng.permutation(len(seq))[:n]
    return [seq[i] for i in idxs]


def is_redundant(material, item):
    """True if material and item share a meaningful word (len ≥ 3) — used
    to avoid awkward titles like 'Kitenge Kitenge Wrap' or 'Cowhide
    Cowhide Rug'."""
    mw = {w for w in material.lower().replace("-", " ").split() if len(w) >= 3}
    iw = {w for w in item.lower().replace("-", " ").split() if len(w) >= 3}
    return any(a in b or b in a for a in mw for b in iw)


# =====================================================================
# Catalog
# =====================================================================

def generate_artisans(rng, n_artisans):
    """Return a list of (artisan_id, display_name) tuples, deduplicated."""
    seen, out, idx = set(), [], 1
    while len(out) < n_artisans:
        # ~55% individuals, ~45% cooperatives
        if rng.random() < 0.55:
            name = f"{pick(rng, FIRST_NAMES)} {pick(rng, COOP_SUFFIXES)}"
        else:
            name = f"{pick(rng, COOP_WORDS)} {pick(rng, COOP_SUFFIXES)}"
        if name in seen:
            continue
        seen.add(name)
        out.append((f"A{idx:03d}", name))
        idx += 1
    return out


def generate_catalog(rng, n_products=400, n_artisans=50):
    """Build the product catalog.

    Returns (df, sku_meta). `sku_meta` is an internal dict of
    sku -> {'item', 'color'} used later by the query generator (those two
    attributes aren't exposed in the output schema but are needed to build
    queries that reference a specific product)."""
    artisans = generate_artisans(rng, n_artisans)

    # Imbalanced artisan assignment: Zipf-ish weights so a few artisans
    # produce lots of items and many have 3–5 items.
    ranks = np.arange(1, n_artisans + 1)
    weights = 1.0 / (ranks ** 0.65)
    weights /= weights.sum()
    # Shuffle so "prolific" isn't bound to the lowest IDs.
    perm = rng.permutation(n_artisans)
    shuffled_artisans = [artisans[i] for i in perm]
    artisan_idx = rng.choice(n_artisans, size=n_products, p=weights)

    cat_keys = list(CATEGORIES.keys())
    products, sku_meta = [], {}

    for i in range(n_products):
        category = pick(rng, cat_keys)
        cat = CATEGORIES[category]
        item = pick(rng, cat["items"])

        # Filter materials to avoid repetitive titles (e.g. "kitenge kitenge
        # wrap"); fall back to the full list if the filter empties it.
        mats_ok = [m for m in cat["materials"] if not is_redundant(m, item)]
        material = pick(rng, mats_ok or cat["materials"])

        color = pick(rng, COLORS_EN)
        adj = pick(rng, ADJECTIVES)
        district = pick(rng, DISTRICTS)
        artisan_id, artisan_name = shuffled_artisans[int(artisan_idx[i])]

        low, high = cat["price_range"]
        # Round to nearest 500 RWF for realism
        price = int(rng.integers(low, high + 1)) // 500 * 500

        sku = f"MIR-{CAT_CODE[category]}-{i + 1:04d}"

        # Four title templates for variety.
        t = int(rng.integers(0, 4))
        if t == 0:
            title = f"{adj} {material.title()} {item.title()} from {district}"
        elif t == 1:
            title = f"{district} {item.title()}, {color.title()}"
        elif t == 2:
            title = f"{color.title()} {material.title()} {item.title()}"
        else:
            title = f"{adj} {item.title()} in {material.title()}"

        # Three description templates.
        d = int(rng.integers(0, 3))
        if d == 0:
            description = (
                f"Handcrafted by {artisan_name} in {district} district, this "
                f"{color} {item} is made from {material}."
            )
        elif d == 1:
            description = (
                f"A {adj.lower()} {item} in {color} {material}, produced by "
                f"{artisan_name} using traditional Rwandan techniques."
            )
        else:
            description = (
                f"Made in {district}, this {item} by {artisan_name} features "
                f"{color} {material} finished by hand."
            )

        products.append({
            "sku": sku,
            "title": title,
            "description": description,
            "category": category,
            "material": material,
            "origin_district": district,
            "price_rwf": price,
            "artisan_id": artisan_id,
        })
        sku_meta[sku] = {"item": item, "color": color}

    return pd.DataFrame(products), sku_meta


# =====================================================================
# Queries
# =====================================================================

def build_specific_query(row, meta, lang, rng):
    """Build a query that references a specific product's attributes."""
    item = meta["item"]
    color = meta["color"]
    material = row["material"]
    district = row["origin_district"]

    if lang == "en":
        templates = [
            f"{color} {material} {item}",
            f"handwoven {item} from {district}",
            f"{material} {item} made in rwanda",
            f"{color} {item} from {district}",
            f"rwandan {material} {item}",
            f"{item} {color} handmade",
        ]
    elif lang == "fr":
        color_fr = FR_COLORS.get(color, color)
        item_fr = FR_ITEMS.get(item, item)
        material_fr = FR_MATERIALS.get(material, material)
        templates = [
            f"{item_fr} en {material_fr} {color_fr}",
            f"{item_fr} {color_fr} de {district}",
            f"{item_fr} artisanal {district}",
            f"{item_fr} en {material_fr} fait main",
            f"{item_fr} {color_fr} Rwanda",
            f"{item_fr} tressé {district}" if "basket" in item or "panier"
            in FR_ITEMS.get(item, "") else f"{item_fr} rwandais {color_fr}",
        ]
    else:  # code-switched
        color_fr = FR_COLORS.get(color, color)
        item_fr = FR_ITEMS.get(item, item)
        material_fr = FR_MATERIALS.get(material, material)
        templates = [
            f"{item} en {material_fr} pour cadeau",
            f"{item_fr} in {color}",
            f"cadeau en {material} pour ma {pick(rng, PERSON_FR)}",
            f"{color} {item} pour {pick(rng, OCCASION_FR)}",
            f"{item_fr} made in rwanda",
            f"{material} {item} pour home decor",
            f"{item_fr} en leather {color}",
        ]
    return pick(rng, templates)


def build_vague_query(category, lang, rng):
    """Build an intent-only query that doesn't name a specific product."""
    cat_fr = FR_CATEGORIES[category]

    if lang == "en":
        templates = [
            f"gift for {pick(rng, PERSON_EN)}",
            "made in rwanda souvenir",
            f"handmade {category}",
            "rwandan craft gift",
            f"{category} made in rwanda",
            "unique rwandan gift",
            f"traditional rwandan {category.split('-')[0]}",
            f"{pick(rng, OCCASION_EN)} gift",
        ]
    elif lang == "fr":
        templates = [
            f"cadeau pour {pick(rng, PERSON_FR)}",
            "cadeau pour femme",
            "souvenir du rwanda",
            "artisanat rwandais",
            f"{cat_fr} fait main",
            "cadeau original rwanda",
            f"cadeau de {pick(rng, OCCASION_FR)}",
        ]
    else:  # code-switched
        templates = [
            "cadeau pour mom",
            f"gift pour ma {pick(rng, PERSON_FR)}",
            f"souvenir rwanda for {pick(rng, PERSON_EN)}",
            f"cadeau artisanal for {pick(rng, OCCASION_EN)}",
            "made in rwanda pour cadeau",
            f"{category} pour ma {pick(rng, PERSON_FR)}",
            f"gift {cat_fr} rwanda",
        ]
    return pick(rng, templates)


def add_typo(text, rng):
    """Introduce a single-character typo in one word (len ≥ 4)."""
    words = text.split()
    candidates = [i for i, w in enumerate(words)
                  if len(w) >= 4 and any(c.isalpha() for c in w)]
    if not candidates:
        return text
    idx = int(rng.choice(candidates))
    w = words[idx]
    op = int(rng.integers(0, 3))
    pos = int(rng.integers(1, len(w) - 1)) if len(w) > 3 else 1
    if op == 0 and pos + 1 < len(w):            # swap adjacent letters
        w = w[:pos] + w[pos + 1] + w[pos] + w[pos + 2:]
    elif op == 1:                                # drop a letter
        w = w[:pos] + w[pos + 1:]
    else:                                        # duplicate a letter
        w = w[:pos] + w[pos] + w[pos:]
    words[idx] = w
    return " ".join(words)


def generate_queries(catalog_df, sku_meta, rng, n_queries=120,
                     typo_rate=0.15):
    """Build multilingual queries + ground-truth SKUs.

    Language mix: ~1/3 English, ~1/3 French, ~1/3 code-switched.
    Intent mix: ~60% specific (template uses a real product's attributes,
    which becomes the ground truth), ~40% vague (category-level intent,
    ground truth is a random product in that category — mirroring the
    challenge framing where a generic e-commerce algorithm returns *some*
    product but it may not be the best local match)."""
    n3 = n_queries // 3
    alloc = {"en": n3, "fr": n3, "code-switched": n_queries - 2 * n3}

    skus_by_cat = {c: catalog_df[catalog_df["category"] == c]["sku"].tolist()
                   for c in CATEGORIES}
    all_skus = catalog_df["sku"].tolist()

    rows, qid = [], 1
    for lang, count in alloc.items():
        for _ in range(count):
            if rng.random() < 0.6:  # specific
                idx = int(rng.integers(0, len(all_skus)))
                sku = all_skus[idx]
                row = catalog_df.iloc[idx]
                text = build_specific_query(row, sku_meta[sku], lang, rng)
                gt_sku = sku
            else:  # vague
                cat = pick(rng, list(CATEGORIES.keys()))
                gt_sku = pick(rng, skus_by_cat[cat])
                text = build_vague_query(cat, lang, rng)

            if rng.random() < typo_rate:
                text = add_typo(text, rng)

            rows.append({
                "query_id": f"Q{qid:03d}",
                "query_text": text,
                "language": lang,
                "global_best_match_sku": gt_sku,
            })
            qid += 1
    return pd.DataFrame(rows)


# =====================================================================
# Click log
# =====================================================================

def generate_click_log(queries_df, catalog_df, rng, n_events=5000,
                       alpha=1.0, n_candidates=10):
    """Generate click events using p(click|rank=r) ∝ (1/r^α) · relevance(r).

    For each query we precompute:
      * A ranking of 10 SKUs (the "global e-commerce algorithm" output):
        ground truth + 7 same-category distractors + 2 cross-category
        distractors. The ground truth sits at position 1 in ~75% of
        rankings and slips to positions 2–3 in ~25% — so a competent
        local algorithm has room to beat the global one.
      * A relevance vector: GT=1.0, same-category=[0.25, 0.50],
        cross-category=[0.05, 0.20]. Combined with the 1/r^α position
        bias this yields realistic click-through patterns where popular
        positions dominate but relevance still modulates the mix.

    Query popularity follows a Zipf-ish distribution (few hot queries,
    long tail). Timestamps are uniformly spread over 30 days."""
    sku_to_cat = dict(zip(catalog_df["sku"], catalog_df["category"]))
    skus_by_cat = {c: catalog_df[catalog_df["category"] == c]["sku"].tolist()
                   for c in CATEGORIES}

    query_ids = queries_df["query_id"].tolist()
    gt_map = dict(zip(queries_df["query_id"],
                      queries_df["global_best_match_sku"]))

    rankings = {}
    weight_vecs = {}  # cached p(click | rank=r) per query
    positions = np.arange(1, n_candidates + 1, dtype=float)
    position_bias = 1.0 / (positions ** alpha)

    for qid in query_ids:
        gt = gt_map[qid]
        gt_cat = sku_to_cat[gt]

        # Same-category distractors (up to 7)
        pool_same = [s for s in skus_by_cat[gt_cat] if s != gt]
        n_same = min(n_candidates - 1 - 2, len(pool_same))
        same_picks = sample_without_replacement(rng, pool_same, n_same)

        # Cross-category distractors (fill the rest)
        cross_pool = [s for c, lst in skus_by_cat.items() if c != gt_cat
                      for s in lst]
        n_cross = n_candidates - 1 - n_same
        cross_picks = sample_without_replacement(rng, cross_pool, n_cross)

        ranking = [gt] + same_picks + cross_picks
        ranking = ranking[:n_candidates]

        # ~25% of the time, global algorithm demotes GT to position 2 or 3
        if rng.random() < 0.25 and len(ranking) > 1:
            new_pos = int(rng.integers(1, min(4, len(ranking))))
            ranking[0], ranking[new_pos] = ranking[new_pos], ranking[0]

        # Relevance scores
        rel = np.empty(len(ranking), dtype=float)
        for j, s in enumerate(ranking):
            if s == gt:
                rel[j] = 1.0
            elif sku_to_cat[s] == gt_cat:
                rel[j] = 0.25 + 0.25 * rng.random()   # 0.25–0.50
            else:
                rel[j] = 0.05 + 0.15 * rng.random()   # 0.05–0.20

        rankings[qid] = ranking
        w = position_bias[:len(ranking)] * rel
        weight_vecs[qid] = w / w.sum()

    # Zipf-ish query popularity, with popularity order shuffled relative
    # to query_id so it's not correlated with ID-order artifacts.
    n_q = len(query_ids)
    q_w = 1.0 / (np.arange(1, n_q + 1) ** 0.8)
    q_w /= q_w.sum()
    popularity_order = [query_ids[i] for i in rng.permutation(n_q)]

    # Pre-sample which-query and timestamp for every event (fast, vectorized).
    q_indices = rng.choice(n_q, size=n_events, p=q_w)
    start = datetime(2026, 3, 1)
    end = start + timedelta(days=30)
    total_sec = int((end - start).total_seconds())
    ts_offsets = rng.integers(0, total_sec, size=n_events)

    # Pre-sample uniform randoms; use them as inverse-CDF draws against each
    # query's cumulative click weights. Avoids 5000 calls to rng.choice.
    cum_weights = {qid: np.cumsum(w) for qid, w in weight_vecs.items()}
    u = rng.random(n_events)

    events = []
    for i in range(n_events):
        qid = popularity_order[int(q_indices[i])]
        pos_idx = int(np.searchsorted(cum_weights[qid], u[i]))
        pos_idx = min(pos_idx, len(rankings[qid]) - 1)
        ts = start + timedelta(seconds=int(ts_offsets[i]))
        events.append({
            "query_id": qid,
            "sku_clicked": rankings[qid][pos_idx],
            "position": pos_idx + 1,
            "timestamp": ts.isoformat(timespec="seconds"),
        })

    df = pd.DataFrame(events)
    df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    df.insert(0, "event_id", [f"E{i + 1:05d}" for i in range(len(df))])
    return df


# =====================================================================
# Entry point
# =====================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic Made-in-Rwanda marketplace data.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outdir", type=str, default=".",
                        help="Directory where CSVs are written.")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"[seed={args.seed}] Generating catalog…")
    catalog_df, sku_meta = generate_catalog(rng)
    catalog_df.to_csv(out / "catalog.csv", index=False, encoding="utf-8")
    print(f"  wrote {out / 'catalog.csv'}  "
          f"({len(catalog_df)} rows, "
          f"{catalog_df['artisan_id'].nunique()} unique artisans)")

    print("Generating queries…")
    queries_df = generate_queries(catalog_df, sku_meta, rng)
    queries_df.to_csv(out / "queries.csv", index=False, encoding="utf-8")
    print(f"  wrote {out / 'queries.csv'}  "
          f"({len(queries_df)} rows, "
          f"languages={queries_df['language'].value_counts().to_dict()})")

    print("Generating click log…")
    clicks_df = generate_click_log(queries_df, catalog_df, rng)
    clicks_df.to_csv(out / "click_log.csv", index=False, encoding="utf-8")
    top = (clicks_df["position"] == 1).mean()
    print(f"  wrote {out / 'click_log.csv'}  "
          f"({len(clicks_df)} rows, position=1 click share: {top:.1%})")


if __name__ == "__main__":
    main()