from pathlib import Path

from src.data.loaders.common import (
    PROCESSED,
    RAW,
    connect,
    save_events,
    sql_string,
    write_json,
)

CATEGORIES = ("All_Beauty", "Arts_Crafts_and_Sewing", "Beauty_and_Personal_Care")


def reviews(path: Path) -> str:
    return f"""
        SELECT user_id, parent_asin AS item_id, rating, "timestamp" AS timestamp_ms
        FROM read_csv({sql_string(path)}, header=true, auto_detect=false,
                      columns={{user_id:'VARCHAR',parent_asin:'VARCHAR',
                                rating:'DOUBLE',timestamp:'BIGINT'}})
    """


def cold_shares(db, train: str, val_end: int) -> dict:
    users, items, cold_users, cold_items = db.execute(
        f"""
        WITH users AS (SELECT DISTINCT user_id FROM {train}),
             items AS (SELECT DISTINCT item_id FROM {train})
        SELECT count(DISTINCT reviews.user_id), count(DISTINCT reviews.item_id),
               count(DISTINCT reviews.user_id) FILTER (WHERE users.user_id IS NULL),
               count(DISTINCT reviews.item_id) FILTER (WHERE items.item_id IS NULL)
        FROM core_zero reviews LEFT JOIN users USING (user_id) LEFT JOIN items USING (item_id)
        WHERE timestamp_ms > ?
    """,
        [val_end],
    ).fetchone()
    return {
        "test_users": users,
        "test_items": items,
        "cold_user_share": cold_users / users if users else None,
        "cold_item_share": cold_items / items if items else None,
    }


def audit_category(db, raw: Path, published: Path) -> dict:
    db.execute(f"CREATE OR REPLACE TEMP TABLE core_zero AS {reviews(raw)}")
    db.execute(f"CREATE OR REPLACE TEMP TABLE core_published AS {reviews(published)}")
    rows, train_end, val_end = db.execute("""
        SELECT count(*), quantile_disc(timestamp_ms, 0.8), quantile_disc(timestamp_ms, 0.9)
        FROM core_zero
    """).fetchone()
    db.execute(
        "CREATE OR REPLACE TEMP TABLE train_core AS "
        "SELECT user_id, item_id FROM core_zero WHERE timestamp_ms <= ?",
        [train_end],
    )
    previous = db.execute("SELECT count(*) FROM train_core").fetchone()[0]
    iterations = 0
    while previous:
        db.execute("""
            CREATE OR REPLACE TEMP TABLE next_core AS
            WITH users AS (SELECT user_id FROM train_core GROUP BY 1 HAVING count(*) >= 5),
                 items AS (SELECT item_id FROM train_core GROUP BY 1 HAVING count(*) >= 5)
            SELECT train_core.* FROM train_core SEMI JOIN users USING (user_id)
            SEMI JOIN items USING (item_id)
        """)
        count = db.execute("SELECT count(*) FROM next_core").fetchone()[0]
        if count == previous:
            break
        iterations += 1
        db.execute("DROP TABLE train_core")
        db.execute("ALTER TABLE next_core RENAME TO train_core")
        previous = count
    db.execute(
        """
        CREATE OR REPLACE TEMP TABLE published_train AS
        SELECT user_id, item_id FROM core_published WHERE timestamp_ms <= ?
    """,
        [train_end],
    )
    selected, absent_users, absent_items = db.execute("""
        WITH users AS (SELECT DISTINCT user_id FROM train_core),
             items AS (SELECT DISTINCT item_id FROM train_core)
        SELECT count(*),
               count(DISTINCT published_train.user_id) FILTER (WHERE users.user_id IS NULL),
               count(DISTINCT published_train.item_id) FILTER (WHERE items.item_id IS NULL)
        FROM published_train LEFT JOIN users USING (user_id) LEFT JOIN items USING (item_id)
    """).fetchone()
    return {
        "zero_core_events": rows,
        "train_end_ms": train_end,
        "val_end_ms": val_end,
        "iterations": iterations,
        "train_only_core_events": previous,
        "published_core_train_events": selected,
        "published_train_users_absent_in_train_core": absent_users,
        "published_train_items_absent_in_train_core": absent_items,
        "published_core_on_zero_core_test": cold_shares(db, "published_train", val_end),
        "train_only_core_on_zero_core_test": cold_shares(db, "train_core", val_end),
    }


def prepare() -> None:
    dataset = "amazon2023"
    raw = RAW / dataset
    sources = [raw / core / f"{name}.csv.gz" for core in ("5core", "0core") for name in CATEGORIES]
    with connect() as db:
        events = " UNION ALL ".join(
            f"""
                SELECT user_id, item_id, timestamp_ms // 1000 AS timestamp, timestamp_ms,
                       'review' AS action_type, rating, {sql_string(name)} AS category
                FROM ({reviews(raw / "5core" / (name + ".csv.gz"))})
            """
            for name in CATEGORIES
        )
        audit = {
            name: audit_category(
                db, raw / "0core" / f"{name}.csv.gz", raw / "5core" / f"{name}.csv.gz"
            )
            for name in CATEGORIES
        }
        save_events(db, dataset, events, sources)
    write_json(PROCESSED / dataset / "core_audit.json", audit)


if __name__ == "__main__":
    prepare()
