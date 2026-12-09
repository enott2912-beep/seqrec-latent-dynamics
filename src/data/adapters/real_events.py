"""Read the E4 public event sources and sample training-eligible users."""

from pathlib import Path
from tempfile import TemporaryDirectory

from src.common.paths import resolve_path
from src.data.loaders.common import connect, extract_zip_files, parquet, sql_string


def mbd_transactions(archive: Path) -> str:
    from src.data.loaders.mbd import extract_partitions

    transactions = archive.parent / "detail/trx"
    marker = transactions / ".archive"
    stat = archive.stat()
    fingerprint = f"{stat.st_size}:{stat.st_mtime_ns}"
    if not marker.is_file() or marker.read_text() != fingerprint:
        extract_partitions(archive, ("detail", "trx"))
        if not any(transactions.glob("fold=*/*.parquet")):
            raise ValueError(f"No transaction partitions in {archive}")
        temporary = marker.with_suffix(".tmp")
        temporary.write_text(fingerprint)
        temporary.replace(marker)
    return parquet(transactions / "fold=*" / "*.parquet")


def sample_events(source: dict, split: dict, seed: int, output: Path, min_history: int) -> None:
    raw = resolve_path(source["raw"])
    if source["name"] == "yambda":
        query = f"""
            SELECT uid::VARCHAR AS user_id, item_id::VARCHAR AS item_id,
                   timestamp::BIGINT AS timestamp, timestamp::BIGINT AS source_time,
                   event_type::VARCHAR AS action_type
            FROM {parquet(raw)}
            WHERE timestamp BETWEEN {int(source["window_start"])} AND {int(source["window_end"])}
        """
    elif source["name"] == "retailrocket":
        extract_zip_files(raw, ("events.csv",))
        events = sql_string(raw.with_name("events.csv"))
        query = f"""
            SELECT visitorid::VARCHAR AS user_id, itemid::VARCHAR AS item_id,
                   timestamp // 1000 AS timestamp, timestamp AS source_time,
                   event AS action_type
            FROM read_csv({events}, header=true, auto_detect=false,
                      columns={{timestamp:'BIGINT',visitorid:'BIGINT',event:'VARCHAR',
                                itemid:'BIGINT',transactionid:'BIGINT'}})
        """
    elif source["name"] == "mbd":
        query = f"""
            SELECT client_id::VARCHAR AS user_id,
                   event_type::VARCHAR || ':' || event_subtype::VARCHAR AS item_id,
                   epoch_us(event_time) // 1000000 AS timestamp,
                   epoch_us(event_time) AS source_time, 'transaction' AS action_type
            FROM {mbd_transactions(raw)}
            WHERE epoch_us(event_time) // 1000000
                  BETWEEN {int(source["window_start"])} AND {int(source["window_end"])}
        """
    else:
        raise ValueError(f"Unknown real event source {source['name']!r}")

    end = int(split["t_train_end"])
    gap_end = end + int(split["gap_seconds"])
    val_end = int(split["t_val_end"])
    users = int(source["max_users"])
    max_events = int(source["max_events_per_split"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp, connect() as db:
        staged = Path(temp) / "events.parquet"
        db.execute(f"CREATE TEMP TABLE events AS {query}")
        db.execute(f"""
            COPY (
                WITH cohort AS (
                    SELECT user_id FROM events WHERE timestamp <= {end}
                    GROUP BY user_id HAVING count(*) >= {int(min_history)}
                    ORDER BY md5(user_id || ':{int(seed)}'), user_id LIMIT {users}
                ), partitions AS (
                    SELECT events.*, CASE WHEN timestamp <= {end} THEN 0
                        WHEN timestamp <= {gap_end} THEN 1
                        WHEN timestamp <= {val_end} THEN 2 ELSE 3 END AS period
                    FROM events JOIN cohort USING (user_id)
                ), recent AS (
                    SELECT * FROM partitions QUALIFY row_number() OVER (
                        PARTITION BY user_id, period
                        ORDER BY source_time DESC, item_id DESC, action_type DESC
                    ) <= {max_events}
                )
                SELECT user_id, item_id, timestamp, action_type, source_time
                FROM recent ORDER BY user_id, source_time, item_id, action_type
            ) TO {sql_string(staged)} (FORMAT PARQUET, COMPRESSION ZSTD)
        """)
        staged.replace(output)
