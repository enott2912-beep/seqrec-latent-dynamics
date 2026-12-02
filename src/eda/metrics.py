from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from math import log2

LENGTHS = (5, 10, 20, 50, 100)
PAUSES = (5, 15, 30, 60)
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
QUANTILE_SQL = str(list(QUANTILES))


def gini(counts: Iterable[int]) -> float | None:
    ordered = sorted(counts)
    total = sum(ordered)
    if not ordered or total == 0:
        return None
    size = len(ordered)
    return sum((2 * rank - size - 1) * count for rank, count in enumerate(ordered, 1)) / (
        size * total
    )


def entropy(labels: Iterable[str]) -> float | None:
    counts = Counter(labels)
    total = counts.total()
    if not total:
        return None
    return -sum((count / total) * log2(count / total) for count in counts.values())


def session_break(pause_seconds: int) -> str:
    return f"previous_timestamp IS NULL OR delta_seconds > {pause_seconds}"


def session_lengths(db, thresholds=PAUSES) -> dict:
    results = {}
    for minutes in thresholds:
        count, lengths = db.execute(f"""
            WITH boundaries AS (
                SELECT *, ({session_break(minutes * 60)})::INTEGER AS starts_session
                FROM ordered
            ), sessions AS (
                SELECT actor, sum(starts_session) OVER (
                    PARTITION BY actor ORDER BY sequence ROWS UNBOUNDED PRECEDING
                ) AS session_number
                FROM boundaries
            ), lengths AS (
                SELECT count(*) AS length FROM sessions GROUP BY actor, session_number
            )
            SELECT count(*), quantile_cont(length, {QUANTILE_SQL}) FROM lengths
        """).fetchone()
        results[str(minutes)] = {"sessions": count, "length_quantiles": lengths}
    return results


def install_ordered_view(db) -> None:
    columns = {column[0] for column in db.execute("DESCRIBE current_events").fetchall()}
    order = "source_order" if "source_order" in columns else "action_type, item_id, category"
    delta = "round(timestamp - lag(timestamp) OVER history, 3)"
    if "timestamp_us" in columns:
        delta = "(timestamp_us - lag(timestamp_us) OVER history) / 1000000.0"
    elif "timestamp_ms" in columns:
        delta = "(timestamp_ms - lag(timestamp_ms) OVER history) / 1000.0"
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE ordered AS
        WITH numbered AS (
            SELECT *, row_number() OVER (
                PARTITION BY actor ORDER BY timestamp, {order}
            ) AS sequence FROM current_events
        )
        , lagged AS (
            SELECT *, lag(timestamp) OVER history AS previous_timestamp,
                   lag(category) OVER history AS previous_category,
                   {delta} AS delta_seconds
            FROM numbered
            WINDOW history AS (PARTITION BY actor ORDER BY sequence)
        )
        SELECT * FROM lagged
    """)


def base_statistics(db) -> dict:
    events, actors, items, pairs, first, last = db.execute("""
        SELECT count(*), count(DISTINCT actor), count(DISTINCT item_id),
               count(DISTINCT (actor, item_id)), min(timestamp), max(timestamp)
        FROM current_events
    """).fetchone()
    actions = dict(
        db.execute("""
        SELECT action_type, count(*) FROM current_events GROUP BY 1 ORDER BY 1
    """).fetchall()
    )
    return {
        "events": events,
        "actors": actors,
        "items": items,
        "unique_pairs": pairs,
        "density": pairs / (actors * items) if actors and items else None,
        "actions": actions,
        "first_timestamp": first,
        "last_timestamp": last,
        "repeat_event_share": (events - pairs) / events if events else None,
    }


def history_statistics(db, cohort_size: int) -> tuple[dict, list]:
    quantiles, *counts = db.execute(f"""
        WITH lengths AS (SELECT count(*) AS length FROM current_events GROUP BY actor)
        SELECT quantile_cont(length, {QUANTILE_SQL}),
               {", ".join(f"count_if(length >= {threshold})" for threshold in LENGTHS)}
        FROM lengths
    """).fetchone()
    active_quantiles = quantiles
    active = db.execute("SELECT count(DISTINCT actor) FROM current_events").fetchone()[0]
    if cohort_size > active:
        quantiles = db.execute(
            f"""
            WITH lengths AS (SELECT count(*) AS length FROM current_events GROUP BY actor)
            SELECT quantile_cont(length, {QUANTILE_SQL}) FROM (
                SELECT length FROM lengths UNION ALL SELECT 0 FROM range(?)
            )
        """,
            [cohort_size - active],
        ).fetchone()[0]
    histogram = db.execute("""
        WITH lengths AS (SELECT count(*) AS length FROM current_events GROUP BY actor)
        SELECT floor(log2(length))::INTEGER AS bucket, count(*) FROM lengths
        GROUP BY 1 ORDER BY 1
    """).fetchall()
    return {
        "cohort_size": cohort_size,
        "without_events": cohort_size - active,
        "quantiles": quantiles,
        "active_quantiles": active_quantiles,
        "at_least": {
            str(length): (count or 0) / cohort_size if cohort_size else None
            for length, count in zip(LENGTHS, counts, strict=True)
        },
    }, histogram


def popularity_statistics(db) -> tuple[dict, list]:
    size, total, weighted, top = db.execute("""
        WITH counts AS (SELECT count(*) AS n FROM current_events GROUP BY item_id),
        ranked AS (SELECT n, row_number() OVER (ORDER BY n) AS r, count(*) OVER () AS k
                   FROM counts)
        SELECT count(*), sum(n), sum((2 * r - k - 1)::HUGEINT * n),
               sum(n) FILTER (WHERE r > k - ceil(k / 100.0))
        FROM ranked
    """).fetchone()
    histogram = db.execute("""
        WITH counts AS (SELECT count(*) AS n FROM current_events GROUP BY item_id)
        SELECT floor(log2(n))::INTEGER AS bucket, count(*) FROM counts
        GROUP BY 1 ORDER BY 1
    """).fetchall()
    return {
        "gini": weighted / (size * total) if total else None,
        "top_one_percent_share": top / total if total else None,
    }, histogram


def interval_statistics(db) -> tuple[dict, list]:
    pairs, zeros, quantiles = db.execute(f"""
        SELECT count(*), count_if(delta_seconds = 0),
               quantile_cont(delta_seconds, {QUANTILE_SQL})
        FROM ordered WHERE delta_seconds IS NOT NULL
    """).fetchone()
    histogram = db.execute("""
        SELECT floor(log2(delta_seconds))::INTEGER AS bucket, count(*)
        FROM ordered WHERE delta_seconds > 0 GROUP BY 1 ORDER BY 1
    """).fetchall()
    return {
        "pairs": pairs,
        "zero_share": zeros / pairs if pairs else None,
        "quantiles_s": quantiles,
    }, histogram


def category_statistics(db, period_sql: str) -> tuple[dict, list]:
    covered, pairs, changes = db.execute("""
        SELECT count(category), count_if(category IS NOT NULL AND previous_category IS NOT NULL
                                         AND timestamp > previous_timestamp),
               count_if(category <> previous_category AND timestamp > previous_timestamp)
        FROM ordered
    """).fetchone()
    if not covered:
        return {"status": "не проверено", "reason": "Нет подтверждённых меток."}, []
    windows, mean_entropy = db.execute("""
        WITH windows AS (
            SELECT list(category) OVER (
                PARTITION BY actor ORDER BY sequence ROWS BETWEEN 19 PRECEDING AND CURRENT ROW
            ) AS labels
            FROM ordered
        )
        SELECT count(*), avg(list_aggregate(labels, 'entropy'))
        FROM windows WHERE list_count(labels) = 20
    """).fetchone()
    drift = db.execute(f"""
        WITH counts AS (
            SELECT {period_sql} AS period, category, count(*) AS events
            FROM ordered WHERE category IS NOT NULL GROUP BY 1, 2
        ), frequencies AS (
            SELECT period, category, events / sum(events) OVER (PARTITION BY period) AS share
            FROM counts
        ), differences AS (
            SELECT period, category, share AS difference FROM frequencies
            UNION ALL
            SELECT period + 1, category, -share FROM frequencies
        ), by_category AS (
            SELECT period, category, sum(difference) AS difference FROM differences GROUP BY 1, 2
        ), periods AS (SELECT DISTINCT period FROM counts)
        SELECT period, sum(abs(difference)) / 2 AS distance
        FROM by_category JOIN periods USING (period)
        WHERE period - 1 IN (SELECT period FROM periods)
        GROUP BY 1 ORDER BY 1
    """).fetchall()
    return {
        "labeled_events": covered,
        "comparable_pairs": pairs,
        "change_share": changes / pairs if pairs else None,
        "entropy_windows": windows,
        "mean_entropy_bits": mean_entropy,
        "drift_total_variation": dict(drift),
    }, drift
