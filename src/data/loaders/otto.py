from __future__ import annotations

import shutil
from pathlib import Path
from zipfile import ZipFile

from src.data.loaders.common import RAW, connect, save_events, sql_string

DATA = RAW / "otto"
PARTS = ("train", "test")


def extract_sessions(archive: Path) -> list[Path]:
    paths = []
    with ZipFile(archive) as source:
        for part in PARTS:
            name = f"otto-recsys-{part}.jsonl"
            path = DATA / name
            paths.append(path)
            if path.is_file() and path.stat().st_size == source.getinfo(name).file_size:
                continue
            pending = path.with_suffix(".tmp")
            with source.open(name) as compressed, pending.open("wb") as target:
                shutil.copyfileobj(compressed, target, 1024 * 1024)
            pending.replace(path)
    return paths


def part_events(path: Path, part: str) -> str:
    return f"""
        SELECT NULL::VARCHAR AS user_id, session::VARCHAR AS session_id,
               event.aid::VARCHAR AS item_id, event.ts // 1000 AS timestamp,
               event.ts AS timestamp_ms, source_order::BIGINT AS source_order,
               CASE event.type WHEN 'clicks' THEN 'click' WHEN 'carts' THEN 'cart'
                               WHEN 'orders' THEN 'order' ELSE event.type END AS action_type,
               NULL::VARCHAR AS category, {sql_string(part)} AS source_split
        FROM (
            SELECT session, unnest(events) AS event,
                   generate_subscripts(events, 1) AS source_order
            FROM read_json({sql_string(path)}, format='newline_delimited',
                           columns={{session: 'BIGINT',
                                     events: 'STRUCT(aid BIGINT, ts BIGINT, type VARCHAR)[]'}})
        )
    """


def prepare() -> None:
    archive = DATA / "recsys-dataset.zip"
    paths = extract_sessions(archive)
    with connect() as db:
        events = " UNION ALL ".join(
            part_events(path, part) for path, part in zip(paths, PARTS, strict=True)
        )
        save_events(db, "otto", events, [archive])


if __name__ == "__main__":
    prepare()
