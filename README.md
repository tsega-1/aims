# Made-in-Rwanda Product Recommender

A "Made in Rwanda" content-based product recommender with a local-boost rule and offline-artisan lead dispatch design.

| Metric | Value |
|---|---|
| NDCG@5 | 0.282 |
| Local-presence rate | 50.8% |

> AIMS KTT Hackathon 2026 · Challenge S2.T1.3

---

## Quickstart

Runs on **free Colab CPU** in under 3 minutes, two commands:

```bash
pip install -r requirements.txt
python generate_data.py && python recommender.py --q "leather boots"
```

`generate_data.py` deterministically produces `catalog.csv`, `queries.csv`, and `click_log.csv` (~2 min). The recommender prints ranked results to stdout.

---

## Architecture

### TF-IDF ranking

We use scikit-learn's `TfidfVectorizer` over product titles and descriptions, scored via cosine similarity. TF-IDF is the right call here: it needs no GPU, no pre-trained weights, and runs in seconds on catalog-scale data. Sentence-transformer embeddings would capture semantic similarity better (e.g. "handbag" ≈ "purse", or "cuir" ≈ "leather" across languages), but they pull in ~400 MB of model weights and require torch — a non-starter for reproducible, CPU-only Colab demos under a time budget. The evaluation section below quantifies exactly where this trade-off hurts.

### Local-boost rule

After TF-IDF ranking, if the top match clears `similarity_threshold`, it is returned with `reason="local match"`. If no catalog item clears the threshold, the recommender falls back to a curated popularity-based selection, annotated `reason="fallback: no strong match"`. This keeps users from being shown weak forced matches when the query has no plausible local substitute (e.g. "iPhone 15").

### Fairness cap (stretch)

`fairness.py` enforces a 15% artisan cap: no single artisan may occupy more than 15% of recommendation slots served in a given day. Counts reset at midnight Africa/Kigali time. This prevents supplier concentration and keeps the marketplace discoverable for smaller producers.

---

## Evaluation

Open `eval.ipynb` in Colab or Jupyter. The notebook computes:

- **NDCG@5** — ranking quality against a graded relevance function built from the `global_best_match_sku` baseline, click-log signal, and category agreement.
- **Local-presence rate** — percentage of queries where the top-3 contains at least one item clearing the similarity threshold (i.e. not a fallback).

### Headline results

| Metric | Value |
|---|---|
| NDCG@5 | 0.282 |
| Local-presence rate | 50.8% |
| Baseline NDCG@5 | 0.932 |
| Queries evaluated | 120 |

The baseline NDCG of 0.932 is reported for completeness but is not an apples-to-apples comparison: the baseline simply returns `global_best_match_sku`, which is by construction the top-scoring item in the relevance function. It is the answer key grading itself. The informative comparison is the per-language breakdown below.

### Performance by query language

| Language | NDCG@5 | Local-presence |
|---|---|---|
| English | 0.521 | 75.0% |
| Code-switched | 0.234 | 50.0% |
| French | 0.091 | 27.5% |

The recommender's performance scales directly with token overlap between query and catalog, and the catalog is English-only. On English queries TF-IDF performs respectably (NDCG 0.521, three-quarters clear the similarity threshold). On French queries — "cadeau en cuir pour femme" against a catalog of "Handcrafted leather handbag from Kigali" — there is essentially no token overlap, so cosine similarity collapses and 72.5% of queries route to the curated fallback. Code-switched queries land predictably in between.

This is the known weakness of TF-IDF: zero cross-lingual semantics. A multilingual sentence embedding (LaBSE, paraphrase-multilingual-MiniLM) would close most of the French gap at the cost of CPU budget and model download size. A lightweight FR→EN query-side dictionary covering the 50 most common Rwandan-market nouns (cuir, cadeau, femme, collier, sac, panier, …) would be the pragmatic middle option and fits within the CPU-only constraint.

The aggregate NDCG@5 of 0.282 reflects the English/French/code-switched query mix rather than a ranking defect on in-language queries.

---

## Product Adaptation

`dispatcher.md` describes a weekly SMS lead-dispatch workflow designed for a 20-artisan pilot. Each Monday, the system batches the prior week's high-intent queries, matches them to artisan catalogs, and sends an SMS summary via a local gateway — no smartphone app required. See [dispatcher.md](dispatcher.md) for the full workflow, Kinyarwanda/English message templates, and 3-month pilot unit economics.

---

## Repo Layout

```
├── README.md
├── requirements.txt
├── generate_data.py      # deterministic synthetic data
├── recommender.py        # TF-IDF + local-boost CLI
├── eval.ipynb            # NDCG@5 & local-presence evaluation
├── fairness.py           # 15% artisan cap (stretch)
├── dispatcher.md         # SMS lead-dispatch design
├── process_log.md        # working timeline
├── SIGNED.md             # honor code
└── LICENSE               # MIT
```

---

## Video Walkthrough

`Unablet to submit due to time`

---

## License & Honor Code

[MIT License](LICENSE) · [Honor code declaration](SIGNED.md)

## Acknowledgements

Built for the **AIMS KTT Hackathon 2026**, Challenge **S2.T1.3**.

Repo: `https://github.com/tsega-1/aims`
