def split_boundaries(db) -> tuple[float, float] | None:
    cuts = db.execute("SELECT quantile_disc(timestamp, [0.8, 0.9]) FROM current_events").fetchone()[
        0
    ]
    return tuple(cuts) if cuts else None


def temporal_audit(db, boundaries: tuple[float, float] | None, gap_seconds: int = 86400) -> dict:
    if boundaries is None:
        return {"status": "не проверено", "reason": "Выборка пуста."}
    train_end, val_end = boundaries
    if train_end + gap_seconds >= val_end:
        return {
            "status": "ограниченно",
            "reason": "Границы не оставляют интервала для val.",
            "train_end": train_end,
            "val_end": val_end,
            "gap_s": gap_seconds,
        }
    db.execute(
        """
        CREATE OR REPLACE TEMP TABLE temporal AS
        SELECT *, CASE WHEN timestamp <= ? THEN 'train' WHEN timestamp <= ? THEN 'gap'
                       WHEN timestamp <= ? THEN 'val' ELSE 'test' END AS part
        FROM current_events
    """,
        [train_end, train_end + gap_seconds, val_end],
    )
    parts = {
        part: {"events": events, "actors": actors, "items": items, "min": low, "max": high}
        for part, events, actors, items, low, high in db.execute("""
            SELECT part, count(*), count(DISTINCT actor), count(DISTINCT item_id),
                   min(timestamp), max(timestamp) FROM temporal GROUP BY part
        """).fetchall()
    }
    for part in ("train", "gap", "val", "test"):
        parts.setdefault(part, {"events": 0, "actors": 0, "items": 0, "min": None, "max": None})
    cold_actors, cold_items, cold_actor_rows, cold_item_rows = db.execute("""
        WITH users AS (SELECT DISTINCT actor FROM temporal WHERE part = 'train'),
             items AS (SELECT DISTINCT item_id FROM temporal WHERE part = 'train')
        SELECT count(DISTINCT test.actor) FILTER (WHERE users.actor IS NULL),
               count(DISTINCT test.item_id) FILTER (WHERE items.item_id IS NULL),
               count_if(users.actor IS NULL), count_if(items.item_id IS NULL)
        FROM temporal test LEFT JOIN users USING (actor) LEFT JOIN items USING (item_id)
        WHERE part = 'test'
    """).fetchone()
    train, val, test = (parts[name] for name in ("train", "val", "test"))
    ready = all(part["events"] for part in (train, val, test))
    overlap = db.execute("""
        SELECT count(*) FROM (
            SELECT actor FROM temporal GROUP BY actor HAVING count(DISTINCT part) > 1
        )
    """).fetchone()[0]
    return {
        "status": "проверено" if ready else "ограниченно",
        "train_end": train_end,
        "val_end": val_end,
        "gap_s": gap_seconds,
        "parts": parts,
        "no_temporal_overlap": (
            train["max"] + gap_seconds < val["min"] and val["max"] < test["min"] if ready else None
        ),
        "cold_actor_share": cold_actors / test["actors"] if test["actors"] else None,
        "cold_item_share": cold_items / test["items"] if test["items"] else None,
        "cold_actor_event_share": cold_actor_rows / test["events"] if test["events"] else None,
        "cold_item_event_share": cold_item_rows / test["events"] if test["events"] else None,
        "actors_across_parts": overlap,
    }
