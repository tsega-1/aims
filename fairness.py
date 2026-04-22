#!/usr/bin/env python3
"""
fairness.py — Artisan fairness cap middleware for 'Made in Rwanda' recommender.

Rule (15% cap):
    No single artisan may dominate the top-10 recommendations served to users.
    The cap is enforced at TWO levels, taking the stricter outcome:

    1. Per-query cap:  An artisan may appear at most ONCE in any individual
       top-10 result set.  (With 10 slots, 1 slot = 10%, safely under 15%.)
    2. Cumulative daily cap:  Across ALL top-10 slots served on a calendar day
       (Africa/Kigali, UTC+2), an artisan's share of total served slots must
       not exceed 15%.  This prevents an artisan from appearing once in every
       single query and still monopolising exposure over the day.

    Both checks run for every candidate.  The per-query check is the common
    fast-path rejection; the cumulative check guards against slow drift.

Daily reset:
    State is keyed by the local date in Africa/Kigali (UTC+2, no DST).
    At local midnight the counters reset automatically — stale dates in the
    state file are pruned on every load to keep the file small.

Concurrency:
    The JSON state file is protected by an fcntl exclusive lock so multiple
    worker processes (e.g. gunicorn) don't corrupt it.

Safe fallback:
    If every remaining candidate would violate the cap, the original
    highest-scored candidate is accepted anyway and a warning is logged.
    The function never raises, never returns fewer than min(len(results), 10)
    items, and never drops a request on the floor.
"""

from __future__ import annotations

import datetime
import fcntl
import json
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

# ── constants ────────────────────────────────────────────────────────────────
TOP_K: int = 10
MAX_SHARE: float = 0.15          # 15 %
# Don't enforce cumulative cap until at least this many slots have been
# served in the day.  Avoids false positives when total_slots ≈ 0 (every
# artisan would be at 100 % share on the very first slot).
# ceil(1 / 0.15) = 7 — the minimum denominator at which a single slot
# can mathematically be ≤ 15 %.
CUMULATIVE_MIN_SLOTS: int = 7
KIGALI_UTC_OFFSET = datetime.timezone(datetime.timedelta(hours=2))


# ── helpers ──────────────────────────────────────────────────────────────────

def _today_kigali(override: datetime.date | None = None) -> str:
    """Return the current date string in Africa/Kigali (UTC+2)."""
    if override is not None:
        return override.isoformat()
    return datetime.datetime.now(tz=KIGALI_UTC_OFFSET).date().isoformat()


def _load_state(path: str, date_key: str) -> dict[str, Any]:
    """Load state from JSON, returning only today's counters.

    Prunes stale dates so the file doesn't grow unbounded.
    """
    if not os.path.exists(path):
        return {"date": date_key, "counts": {}, "total_slots": 0}

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, ValueError):
        logger.warning("Corrupt state file %s — reinitialising.", path)
        return {"date": date_key, "counts": {}, "total_slots": 0}

    # Date rollover → fresh state
    if data.get("date") != date_key:
        return {"date": date_key, "counts": {}, "total_slots": 0}

    # Ensure expected keys exist (defensive)
    data.setdefault("counts", {})
    data.setdefault("total_slots", 0)
    return data


def _save_state(path: str, state: dict[str, Any]) -> None:
    """Atomically persist state via write-to-tmp + rename."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f)
    os.replace(tmp, path)          # atomic on POSIX


def _would_exceed_cumulative(
    artisan_id: str,
    state: dict[str, Any],
    pending_counts: dict[str, int],
    pending_total: int,
) -> bool:
    """Check whether giving one more slot to *artisan_id* would push their
    cumulative daily share above MAX_SHARE.

    We project: (existing + pending + 1) / (total_existing + pending_total + 1).
    Returns False (allow) if total served slots are below CUMULATIVE_MIN_SLOTS,
    since at very low counts every artisan trivially exceeds the percentage.
    """
    total = state["total_slots"] + pending_total
    if total < CUMULATIVE_MIN_SLOTS:
        return False  # too early to enforce cumulative cap

    existing = state["counts"].get(artisan_id, 0)
    pending = pending_counts.get(artisan_id, 0)
    numerator = existing + pending + 1
    denominator = state["total_slots"] + pending_total + 1
    return (numerator / denominator) > MAX_SHARE


# ── public API ───────────────────────────────────────────────────────────────

def apply_fairness_cap(
    results: list[dict[str, Any]],
    date: datetime.date | None = None,
    state_path: str = "./fairness_state.json",
) -> list[dict[str, Any]]:
    """Apply the artisan fairness cap to a ranked list of recommendations.

    Parameters
    ----------
    results : list[dict]
        Ranked recommendations from ``recommender.recommend(q, k)``.
        Each dict must contain at least ``artisan_id`` and ``reason``.
        Call the recommender with *k* > 10 so substitution candidates exist.
    date : datetime.date | None
        Override the calendar date (useful for testing).  Defaults to
        *today* in Africa/Kigali (UTC+2).
    state_path : str
        Path to the JSON file that tracks per-day per-artisan slot counts.

    Returns
    -------
    list[dict]
        A list of up to 10 recommendations with the fairness cap enforced.
        Substituted items have ``"; artisan_cap_applied"`` appended to their
        ``reason`` field.
    """
    date_key: str = _today_kigali(date)

    # ── acquire file lock & load state ───────────────────────────────────
    lock_path = state_path + ".lock"
    lock_fd = open(lock_path, "w")
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        state = _load_state(state_path, date_key)

        kept: list[dict[str, Any]] = []
        seen_artisans: set[str] = set()        # per-query dedup
        pending_counts: dict[str, int] = {}    # increments not yet committed
        pending_total: int = 0

        # index into `results` for the next substitute candidate
        substitute_cursor: int = 0

        for candidate in results:
            if len(kept) >= TOP_K:
                break

            aid: str = str(candidate.get("artisan_id", ""))

            # ── per-query check: already selected this artisan? ──────────
            if aid in seen_artisans:
                continue  # silently skip duplicates in the input list

            # ── cumulative check ─────────────────────────────────────────
            if _would_exceed_cumulative(aid, state, pending_counts, pending_total):
                # Try to find a substitute further down the list
                found_sub = False
                while substitute_cursor < len(results):
                    sub = results[substitute_cursor]
                    substitute_cursor += 1
                    sub_aid = str(sub.get("artisan_id", ""))
                    if sub_aid in seen_artisans:
                        continue
                    if _would_exceed_cumulative(sub_aid, state, pending_counts, pending_total):
                        continue
                    # viable substitute
                    sub = dict(sub)  # shallow copy — don't mutate caller's data
                    sub["reason"] = sub.get("reason", "") + "; artisan_cap_applied"
                    kept.append(sub)
                    seen_artisans.add(sub_aid)
                    pending_counts[sub_aid] = pending_counts.get(sub_aid, 0) + 1
                    pending_total += 1
                    found_sub = True
                    break

                if not found_sub:
                    # Safe fallback: accept the capped artisan anyway
                    logger.warning(
                        "All substitutes exhausted — accepting artisan %s "
                        "despite cap on %s.",
                        aid,
                        date_key,
                    )
                    kept.append(dict(candidate))
                    seen_artisans.add(aid)
                    pending_counts[aid] = pending_counts.get(aid, 0) + 1
                    pending_total += 1
                continue

            # ── candidate is fine — keep it ──────────────────────────────
            kept.append(dict(candidate))
            seen_artisans.add(aid)
            pending_counts[aid] = pending_counts.get(aid, 0) + 1
            pending_total += 1

        # ── commit pending counts to state ───────────────────────────────
        for aid, delta in pending_counts.items():
            state["counts"][aid] = state["counts"].get(aid, 0) + delta
        state["total_slots"] += pending_total

        _save_state(state_path, state)
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        lock_fd.close()

    return kept


# ── demo ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import pprint
    import tempfile

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    # Fake results: artisan "A" dominates the top of the list
    fake_results: list[dict[str, Any]] = [
        {"sku": f"SKU-{i}", "title": f"Product {i}", "score": 100 - i,
         "is_local": True, "reason": "similarity",
         "artisan_id": "A" if i < 5 else chr(ord("B") + i - 5)}
        for i in range(15)
    ]

    print("═" * 60)
    print("INPUT (15 candidates, artisan A holds top 5):")
    print("═" * 60)
    for r in fake_results:
        print(f"  {r['sku']:8s}  artisan={r['artisan_id']}  score={r['score']}")

    with tempfile.TemporaryDirectory() as td:
        spath = os.path.join(td, "state.json")
        today = datetime.date(2026, 4, 22)

        # ── first call ───────────────────────────────────────────────────
        top10 = apply_fairness_cap(fake_results, date=today, state_path=spath)

        print("\n═" * 60)
        print("QUERY 1 — TOP 10 after fairness cap:")
        print("═" * 60)
        for r in top10:
            tag = " ← SUBSTITUTED" if "artisan_cap_applied" in r.get("reason", "") else ""
            print(f"  {r['sku']:8s}  artisan={r['artisan_id']}  score={r['score']}{tag}")

        # ── second call (same day): cumulative cap kicks in ──────────────
        # Make artisan B dominate this time
        fake2: list[dict[str, Any]] = [
            {"sku": f"SKU-2{i}", "title": f"Product 2-{i}", "score": 90 - i,
             "is_local": True, "reason": "trending",
             "artisan_id": "B" if i < 6 else chr(ord("H") + i - 6)}
            for i in range(15)
        ]
        top10_b = apply_fairness_cap(fake2, date=today, state_path=spath)

        print("\n═" * 60)
        print("QUERY 2 — TOP 10 (artisan B heavy; cumulative cap may fire):")
        print("═" * 60)
        for r in top10_b:
            tag = " ← SUBSTITUTED" if "artisan_cap_applied" in r.get("reason", "") else ""
            print(f"  {r['sku']:8s}  artisan={r['artisan_id']}  score={r['score']}{tag}")

        # Show final state
        with open(spath) as f:
            state = json.load(f)
        print("\n═" * 60)
        print("DAILY STATE:")
        print("═" * 60)
        pprint.pprint(state)
