#!/usr/bin/env python3
"""
Made-in-Rwanda content-based product recommender.

================================================================================
Local-boost rule (operationalized)
================================================================================

All catalog items are local by construction — this is the 'Made in Rwanda'
catalog. The brief's intent is: if the "global e-commerce winner" has no viable
local substitute, the system should surface a curated fallback instead of
forcing a poor TF-IDF match.

We operationalize "no local substitute" as: no catalog item's cosine similarity
to the query exceeds `similarity_threshold` (default 0.15).

- If the top TF-IDF match's similarity > threshold:
    → return top-k normally, each annotated reason="local match".
- Otherwise (fallback):
    → infer the query's most likely category from the top-1 catalog match
      (even when it sits below the threshold) provided that match has any
      nonzero similarity. If the top-1 similarity is zero (no token overlap
      at all), fall back to catalog-wide popularity.
    → rank candidates in that category by click_log popularity (desc),
      return top-k with reason="fallback: no strong match".

Note on the `score` field in fallback rows: it carries the raw click count
(a popularity signal) rather than a cosine value, because cosine is near zero
precisely in the regime where the fallback fires. The `reason` field
disambiguates which scoring regime produced the row.

Threshold choice: 0.15 is a conservative default for short, multi-language
queries over a modest artisan catalog. With bigrams + sublinear_tf + L2
normalization, values in [0.10, 0.20] empirically separate "at least one
meaningful content-term overlap" from "noise leaking through common tokens."
The threshold is exposed on the constructor and the CLI (--threshold) for
tuning against the provided click_log.

================================================================================
Architecture
================================================================================

`Vectorizer` is a Protocol that isolates ranking from representation. The
bundled `TfidfVectorizerAdapter` wraps sklearn's TfidfVectorizer. A future
`SentenceEmbeddingAdapter` (e.g., SBERT, LaBSE) can be dropped in without
touching `Recommender`, provided it exposes `fit_transform(corpus) -> matrix`
and `transform(texts) -> matrix`, where the matrix is accepted by
`sklearn.metrics.pairwise.cosine_similarity` (any 2-D row-per-doc array or
sparse matrix qualifies).
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol, Sequence, runtime_checkable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# Bilingual stopwords (EN + small curated, accent-stripped FR list)
# ---------------------------------------------------------------------------
# sklearn ships English stopwords only. For code-switched EN/FR queries we
# extend with a minimal French set. Entries are kept accent-free so they
# survive `strip_accents="unicode"` preprocessing without tripping sklearn's
# "stop_words may be inconsistent with preprocessing" warning.
# The list is intentionally small — aggressive stopword stripping on a small
# artisan catalog risks removing content-bearing tokens.
_FRENCH_STOPWORDS: frozenset[str] = frozenset({
    "le", "la", "les", "un", "une", "des", "du", "de", "d",
    "et", "ou", "mais", "donc", "car", "ni",
    "je", "tu", "il", "elle", "on", "nous", "vous", "ils", "elles",
    "mon", "ma", "mes", "ton", "ta", "tes", "son", "sa", "ses",
    "notre", "votre", "leur", "leurs",
    "ce", "cet", "cette", "ces",
    "qui", "que", "quoi", "dont",
    "est", "sont", "etait", "etaient",
    "avec", "sans", "pour", "par", "sur", "sous", "dans", "en", "a",
    "au", "aux",
    "pas", "ne", "plus", "tres",
    "j", "l", "s", "t", "n", "m", "c", "qu",
})

BILINGUAL_STOPWORDS: list[str] = sorted(set(ENGLISH_STOP_WORDS) | _FRENCH_STOPWORDS)


# ---------------------------------------------------------------------------
# Vectorizer interface
# ---------------------------------------------------------------------------
@runtime_checkable
class Vectorizer(Protocol):
    """Minimal interface a swappable vectorizer must satisfy.

    Implementations must return matrix-like objects that
    `sklearn.metrics.pairwise.cosine_similarity` accepts (scipy sparse or
    dense numpy, 2-D, row-per-document).
    """

    def fit_transform(self, corpus: Sequence[str]) -> Any: ...
    def transform(self, texts: Sequence[str]) -> Any: ...


class TfidfVectorizerAdapter:
    """TF-IDF implementation of the `Vectorizer` protocol.

    Configuration rationale:
      - strip_accents="unicode"   → handles French diacritics.
      - lowercase=True            → case-insensitive matching.
      - bilingual EN+FR stopwords → handles code-switched queries.
      - ngram_range=(1, 2)        → captures multi-word product terms
                                    ("leather boots", "woven basket").
      - sublinear_tf=True         → dampens term-frequency saturation,
                                    reducing the influence of repetitive
                                    product descriptions.
      - min_df=1                  → robust on small hackathon catalogs.
      - norm="l2"                 → enables cosine via dot product.
    """

    def __init__(
        self,
        *,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 1,
        sublinear_tf: bool = True,
        stop_words: Iterable[str] | None = None,
    ) -> None:
        self._vec: TfidfVectorizer = TfidfVectorizer(
            strip_accents="unicode",
            lowercase=True,
            stop_words=list(stop_words) if stop_words is not None else BILINGUAL_STOPWORDS,
            ngram_range=ngram_range,
            min_df=min_df,
            sublinear_tf=sublinear_tf,
            norm="l2",
        )

    def fit_transform(self, corpus: Sequence[str]) -> Any:
        return self._vec.fit_transform(corpus)

    def transform(self, texts: Sequence[str]) -> Any:
        return self._vec.transform(texts)


# ---------------------------------------------------------------------------
# Catalog column names
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _CatalogFields:
    SKU: str = "sku"
    TITLE: str = "title"
    DESCRIPTION: str = "description"
    CATEGORY: str = "category"
    MATERIAL: str = "material"
    ORIGIN_DISTRICT: str = "origin_district"
    PRICE_RWF: str = "price_rwf"
    ARTISAN_ID: str = "artisan_id"


CF = _CatalogFields()


# ---------------------------------------------------------------------------
# Recommender
# ---------------------------------------------------------------------------
class Recommender:
    """Content-based recommender with a local-boost / popularity fallback.

    The vectorizer is fit exactly once in `__init__`; the fitted model and
    document-term matrix are held in memory so `recommend()` is a single
    sparse transform + one cosine pass — trivially sub-250ms on catalogs
    into the tens of thousands.

    Example
    -------
        rec = Recommender.from_csv("catalog.csv", "click_log.csv")
        hits = rec.recommend("leather boots", k=5)
    """

    def __init__(
        self,
        catalog: pd.DataFrame,
        click_log: pd.DataFrame | None = None,
        *,
        vectorizer: Vectorizer | None = None,
        similarity_threshold: float = 0.15,
    ) -> None:
        required = {CF.SKU, CF.TITLE, CF.DESCRIPTION, CF.CATEGORY, CF.MATERIAL}
        missing = required - set(catalog.columns)
        if missing:
            raise ValueError(f"catalog is missing required columns: {sorted(missing)}")

        self.catalog: pd.DataFrame = catalog.reset_index(drop=True).copy()
        self.catalog[CF.SKU] = self.catalog[CF.SKU].astype(str)
        self.similarity_threshold: float = float(similarity_threshold)
        self.vectorizer: Vectorizer = vectorizer or TfidfVectorizerAdapter()

        # Build and cache the document-term matrix. This is the one-time cost;
        # every `recommend()` call only does a single transform + cosine.
        docs: list[str] = self._build_docs(self.catalog)
        self._doc_matrix: Any = self.vectorizer.fit_transform(docs)

        # Precompute popularity (sku -> click count) for the fallback branch.
        self._popularity: dict[str, int] = self._build_popularity(click_log)

    # -- Construction helpers -----------------------------------------------

    @classmethod
    def from_csv(
        cls,
        catalog_path: str | Path,
        click_log_path: str | Path | None = None,
        *,
        vectorizer: Vectorizer | None = None,
        similarity_threshold: float = 0.15,
    ) -> "Recommender":
        catalog = pd.read_csv(catalog_path)
        clicks = pd.read_csv(click_log_path) if click_log_path else None
        return cls(
            catalog=catalog,
            click_log=clicks,
            vectorizer=vectorizer,
            similarity_threshold=similarity_threshold,
        )

    @staticmethod
    def _build_docs(catalog: pd.DataFrame) -> list[str]:
        """Concatenate title + description + category + material per row."""
        title = catalog[CF.TITLE].fillna("").astype(str)
        desc = catalog[CF.DESCRIPTION].fillna("").astype(str)
        cat = catalog[CF.CATEGORY].fillna("").astype(str)
        mat = catalog[CF.MATERIAL].fillna("").astype(str)
        return (title + " " + desc + " " + cat + " " + mat).tolist()

    @staticmethod
    def _build_popularity(click_log: pd.DataFrame | None) -> dict[str, int]:
        if click_log is None or click_log.empty or "sku_clicked" not in click_log.columns:
            return {}
        counts: Counter[str] = Counter(click_log["sku_clicked"].astype(str).tolist())
        return dict(counts)

    # -- Public API ---------------------------------------------------------

    def recommend(self, q: str, k: int = 5) -> list[dict]:
        """Return top-k ranked items for query `q`.

        See module docstring for the local-boost / fallback semantics.
        """
        if not isinstance(q, str) or not q.strip() or k <= 0:
            return []

        q_vec: Any = self.vectorizer.transform([q])
        sims: np.ndarray = cosine_similarity(q_vec, self._doc_matrix).ravel()
        top_sim: float = float(sims.max()) if sims.size else 0.0

        if top_sim > self.similarity_threshold:
            return self._top_k_by_similarity(sims, k, reason="local match")

        # Fallback branch: infer a category from any weak signal, then rank
        # by click-log popularity within it.
        guessed_category: str | None = self._guess_category(sims)
        return self._popularity_fallback(guessed_category, k)

    # -- Internals ----------------------------------------------------------

    def _top_k_by_similarity(
        self, sims: np.ndarray, k: int, *, reason: str
    ) -> list[dict]:
        k = min(k, int(sims.size))
        if k == 0:
            return []
        # argpartition is O(n) for selecting top-k; sort only the k candidates.
        cand = np.argpartition(-sims, kth=k - 1)[:k]
        cand = cand[np.argsort(-sims[cand])]

        out: list[dict] = []
        for idx in cand:
            row = self.catalog.iloc[int(idx)]
            out.append({
                "sku": str(row[CF.SKU]),
                "title": str(row[CF.TITLE]),
                "score": float(sims[idx]),
                "is_local": True,  # every catalog item is 'Made in Rwanda'.
                "reason": reason,
            })
        return out

    def _guess_category(self, sims: np.ndarray) -> str | None:
        """Return the category of the top-1 catalog match, if any signal."""
        if sims.size == 0 or float(sims.max()) <= 0.0:
            return None
        top_idx: int = int(np.argmax(sims))
        cat = self.catalog.iloc[top_idx][CF.CATEGORY]
        if pd.isna(cat):
            return None
        return str(cat)

    def _popularity_fallback(self, category: str | None, k: int) -> list[dict]:
        if category is not None:
            pool = self.catalog[self.catalog[CF.CATEGORY] == category]
            if pool.empty:  # defensive: unexpected category value
                pool = self.catalog
        else:
            pool = self.catalog

        # Rank by click count (desc); stable tiebreak on sku for determinism.
        pop_series = pool[CF.SKU].map(lambda s: self._popularity.get(str(s), 0))
        pool = pool.assign(_pop=pop_series)
        pool = pool.sort_values(
            by=["_pop", CF.SKU], ascending=[False, True], kind="mergesort"
        ).head(k)

        out: list[dict] = []
        for _, row in pool.iterrows():
            out.append({
                "sku": str(row[CF.SKU]),
                "title": str(row[CF.TITLE]),
                "score": float(row["_pop"]),  # popularity count, not cosine
                "is_local": True,
                "reason": "fallback: no strong match",
            })
        return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _format_table(results: list[dict]) -> str:
    if not results:
        return "(no results)"
    headers = ["#", "sku", "title", "score", "is_local", "reason"]
    rows = [
        [
            str(i + 1),
            r["sku"],
            r["title"],
            f"{r['score']:.4f}",
            "Y" if r["is_local"] else "N",
            r["reason"],
        ]
        for i, r in enumerate(results)
    ]
    widths = [
        max(len(h), max(len(row[j]) for row in rows)) for j, h in enumerate(headers)
    ]

    def line(cells: list[str]) -> str:
        return "  ".join(c.ljust(widths[j]) for j, c in enumerate(cells))

    sep = "-" * (sum(widths) + 2 * (len(widths) - 1))
    return "\n".join([line(headers), sep, *[line(r) for r in rows]])


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Made-in-Rwanda TF-IDF recommender.")
    p.add_argument("--q", required=True, help="query text")
    p.add_argument("--k", type=int, default=5, help="top-k results (default: 5)")
    p.add_argument("--catalog", default="catalog.csv", help="path to catalog.csv")
    p.add_argument("--clicks", default="click_log.csv", help="path to click_log.csv")
    p.add_argument(
        "--threshold",
        type=float,
        default=0.15,
        help="cosine similarity threshold for local match (default: 0.15)",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    clicks_path: Path | None = (
        Path(args.clicks) if Path(args.clicks).exists() else None
    )
    rec = Recommender.from_csv(
        args.catalog,
        clicks_path,
        similarity_threshold=args.threshold,
    )
    results = rec.recommend(args.q, k=args.k)
    print(f"Query: {args.q!r}   (k={args.k}, threshold={args.threshold})")
    print(_format_table(results))


if __name__ == "__main__":
    main()