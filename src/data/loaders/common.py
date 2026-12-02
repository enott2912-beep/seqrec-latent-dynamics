from __future__ import annotations

import hashlib
import json
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed" / "eda"
RESULTS = ROOT / "results" / "eda"


def sql_string(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def parquet(path: Path) -> str:
    return f"read_parquet({sql_string(path)})"


def connect() -> duckdb.DuckDBPyConnection:
    spill = PROCESSED / "spill"
    spill.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(
        config={
            "memory_limit": "4GB",
            "threads": 4,
            "temp_directory": str(spill),
            "preserve_insertion_order": False,
        }
    )


def file_info(path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"name": path.name, "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    pending.replace(path)


def save_events(db: duckdb.DuckDBPyConnection, dataset: str, query: str, sources: list[Path]):
    folder = PROCESSED / dataset
    folder.mkdir(parents=True, exist_ok=True)
    pending = folder / "events.tmp.parquet"
    db.execute(f"COPY ({query}) TO {sql_string(pending)} (FORMAT PARQUET, COMPRESSION ZSTD)")
    pending.replace(folder / "events.parquet")
    write_json(folder / "manifest.json", {"sources": [file_info(path) for path in sources]})


def extract_zip_files(archive: Path, members: tuple[str, ...]) -> None:
    import shutil
    from zipfile import ZipFile

    with ZipFile(archive) as source:
        for member in members:
            path = archive.parent / Path(member).name
            if path.is_file() and path.stat().st_size == source.getinfo(member).file_size:
                continue
            pending = path.with_suffix(".tmp")
            with source.open(member) as compressed, pending.open("wb") as target:
                shutil.copyfileobj(compressed, target, 1024 * 1024)
            pending.replace(path)
