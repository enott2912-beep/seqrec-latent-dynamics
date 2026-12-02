from __future__ import annotations

import shutil
import tarfile
from pathlib import Path, PurePosixPath

from src.data.loaders.common import (
    PROCESSED,
    RAW,
    connect,
    parquet,
    save_events,
    sql_string,
)


def extract_partitions(archive: Path, prefix: tuple[str, ...]) -> None:
    with tarfile.open(archive, "r|gz") as source:
        for member in source:
            location = PurePosixPath(member.name)
            if (
                not member.isfile()
                or location.parts[: len(prefix)] != prefix
                or len(location.parts) != len(prefix) + 2
                or not location.parts[-2].startswith("fold=")
                or location.suffix != ".parquet"
            ):
                continue
            path = archive.parent.joinpath(*location.parts)
            if path.is_file() and path.stat().st_size == member.size:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            pending = path.with_suffix(".tmp")
            with source.extractfile(member) as compressed, pending.open("wb") as target:
                shutil.copyfileobj(compressed, target, 1024 * 1024)
            pending.replace(path)


def prepare() -> None:
    raw = RAW / "mbd"
    detail, targets = raw / "detail.tar.gz", raw / "targets.tar.gz"
    extract_partitions(detail, ("detail", "trx"))
    extract_partitions(targets, ("targets",))
    transactions = parquet(raw / "detail" / "trx" / "fold=*" / "*.parquet")
    product_targets = parquet(raw / "targets" / "fold=*" / "*.parquet")
    with connect() as db:
        save_events(
            db,
            "mbd",
            f"""
            SELECT client_id AS user_id, event_type || ':' || event_subtype AS item_id,
                   epoch_us(event_time) // 1000000 AS timestamp,
                   epoch_us(event_time) AS timestamp_us, 'transaction' AS action_type,
                   event_type::VARCHAR AS category, event_type, event_subtype, amount, currency
            FROM {transactions}
        """,
            [detail, targets],
        )
        folder = PROCESSED / "mbd"
        pending = folder / "targets.tmp.parquet"
        db.execute(f"""
            COPY (
                SELECT client_id, mon::DATE AS reporting_month,
                       target_1, target_2, target_3, target_4 FROM {product_targets}
            ) TO {sql_string(pending)} (FORMAT PARQUET, COMPRESSION ZSTD)
        """)
        pending.replace(folder / "targets.parquet")


if __name__ == "__main__":
    prepare()
