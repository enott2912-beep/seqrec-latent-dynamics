from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from IPython.display import display

from src.data.loaders.common import PROCESSED, RESULTS, connect, parquet, sql_string, write_json
from src.eda.metrics import (
    QUANTILES,
    base_statistics,
    category_statistics,
    history_statistics,
    install_ordered_view,
    interval_statistics,
    popularity_statistics,
    session_lengths,
)
from src.eda.protocol import split_boundaries, temporal_audit

UTC_TIME = "make_timestamp(round(timestamp * 1000000)::BIGINT)"

UNVERIFIED = "не проверено"
SUITABLE = "подходит"
LIMITED = "ограниченно"
UNSUITABLE = "не подходит"


class DatasetEDA:
    def __init__(
        self,
        dataset: str,
        sample_users: int | None,
        seed: int,
        *,
        license_name: str,
        accuracy: str,
        user_level: bool = True,
        calendar: bool = True,
        period_sql: str | None = None,
        use_milliseconds: bool = False,
        use_microseconds: bool = False,
        clock_label: str = "UTC",
        hour_activity: bool = True,
        stratify_by_category: bool = False,
    ):
        if sample_users is not None and (type(sample_users) is not int or sample_users < 1):
            raise ValueError("SAMPLE_USERS должен быть положительным целым числом или None.")
        self.dataset = dataset
        self.output = RESULTS / dataset
        self.output.mkdir(parents=True, exist_ok=True)
        self.db = connect()
        self.calendar = calendar
        self.clock_label = clock_label
        self.hour_activity = hour_activity
        self.period_sql = period_sql or (
            f"date_diff('month', DATE '1970-01-01', {UTC_TIME})"
            if calendar
            else "floor(timestamp / 2592000)::BIGINT"
        )
        self.variants = {}
        self.figures = {}
        self.summary = {
            "schema_version": 1,
            "dataset": dataset,
            "license": license_name,
            "timestamp_precision": accuracy,
            "has_users": user_level,
            "parameters": {"sample_users": sample_users, "seed": seed, "quantiles": QUANTILES},
            "variants": self.variants,
        }
        prepared = PROCESSED / dataset
        self.path = prepared / "events.parquet"
        manifest = prepared / "manifest.json"
        self.ready = self.path.is_file() and manifest.is_file()
        self.summary["status"] = "проверено" if self.ready else UNVERIFIED
        if not self.ready:
            self.summary["reason"] = "Нет подготовленных событий. См. docs/datasets.md."
            return
        self.summary.update(json.loads(manifest.read_text(encoding="utf-8")))
        actor = "user_id" if user_level else "session_id"
        columns = "*"
        if use_microseconds:
            columns = "* REPLACE (timestamp_us / 1000000.0 AS timestamp)"
        elif use_milliseconds:
            columns = "* REPLACE (timestamp_ms / 1000.0 AS timestamp)"
        self.db.execute(f"""
            CREATE TEMP VIEW source AS
            SELECT {columns}, {actor} AS actor FROM {parquet(self.path)}
        """)
        self.summary["source_size"] = base_source_counts(self.db, user_level)
        limit = "" if sample_users is None else f"LIMIT {sample_users}"
        rank = f"md5(actor || ':' || {sql_string(str(seed))}), actor"
        if stratify_by_category and sample_users is not None:
            self.db.execute(f"""
                CREATE TEMP TABLE cohort AS
                SELECT actor, category FROM (SELECT DISTINCT actor, category FROM source)
                QUALIFY row_number() OVER (PARTITION BY category ORDER BY {rank}) <= {sample_users}
            """)
            join_keys = "actor, category"
        else:
            self.db.execute(f"""
                CREATE TEMP TABLE cohort AS
                SELECT DISTINCT actor FROM source WHERE actor IS NOT NULL ORDER BY {rank} {limit}
            """)
            join_keys = "actor"
        self.db.execute(f"""
            CREATE TEMP TABLE sample AS
            SELECT source.* FROM source SEMI JOIN cohort USING ({join_keys})
        """)
        self.cohort_size = self.db.execute("SELECT count(DISTINCT actor) FROM cohort").fetchone()[0]

    def section(self, name: str):
        if not self.ready:
            return self.summary["reason"]
        return {name_: section[name] for name_, section in self.variants.items()}

    def show_section(self, name: str) -> None:
        display(self.section(name))
        for figure in self.figures.get(name, []):
            display(figure)

    def analyze(
        self,
        name: str,
        *,
        where: str = "true",
        cohort_size: int | None = None,
        fixed_boundaries: bool = False,
        minute_sessions: bool = True,
        gap_seconds: int = 86400,
    ) -> None:
        if not self.ready:
            return
        self.db.execute(
            f"CREATE OR REPLACE TEMP VIEW current_events AS SELECT * FROM sample WHERE {where}"
        )
        install_ordered_view(self.db)
        base = base_statistics(self.db)
        history, lengths = history_statistics(
            self.db, self.cohort_size if cohort_size is None else cohort_size
        )
        popularity, tail = popularity_statistics(self.db)
        intervals, deltas = interval_statistics(self.db)
        category, drift = category_statistics(self.db, self.period_sql)
        category["event_coverage"] = (
            category.get("labeled_events", 0) / base["events"] if base["events"] else None
        )
        calendar = self.calendar_activity(name) if self.calendar else {"status": UNVERIFIED}
        sessions = (
            session_lengths(self.db)
            if minute_sessions
            else {"status": "не применимо", "reason": "Точность времени грубее минутных порогов."}
        )
        if minute_sessions and base["events"]:
            self.plot(
                [(int(minutes), values["sessions"]) for minutes, values in sessions.items()],
                name,
                "session_sensitivity",
                "Порог паузы, мин.",
                "Сессии, шт.",
            )
        if not fixed_boundaries or not self.variants:
            self.boundaries = split_boundaries(self.db)
        self.variants[name] = {
            "base": base,
            "time": {"intervals": intervals, "calendar": calendar, "sessions": sessions},
            "history": history,
            "popularity": popularity,
            "dynamics": category,
            "protocol": temporal_audit(self.db, self.boundaries, gap_seconds),
        }
        self.plot_log_buckets(lengths, name, "history", "События в истории, шт.", "Истории, шт.")
        self.plot_log_buckets(tail, name, "popularity", "События на элемент, шт.", "Элементы, шт.")
        self.plot_log_buckets(deltas, name, "delta", "Пауза Δτ, с", "Интервалы, шт.")
        self.plot(drift, name, "drift", "Временной период, индекс", "Полная вариация, доля")

    def plot(self, points: list, variant: str, key: str, xlabel: str, ylabel: str, *, log=False):
        if not points:
            return
        x, y = zip(*points, strict=True)
        fig, axis = plt.subplots(figsize=(6, 3))
        axis.plot(x, y, marker=".", linewidth=1)
        if log:
            axis.set_xscale("log", base=2)
            axis.set_yscale("log")
        axis.set(xlabel=xlabel, ylabel=ylabel, title=variant)
        fig.tight_layout()
        plt.close(fig)
        section = {
            "history": "history",
            "popularity": "popularity",
            "drift": "dynamics",
        }.get(key, "time")
        self.figures.setdefault(section, []).append(fig)

    def plot_log_buckets(self, rows, variant, key, xlabel, ylabel):
        self.plot(
            [(2**bucket, count) for bucket, count in rows], variant, key, xlabel, ylabel, log=True
        )

    def calendar_activity(self, name: str) -> dict:
        activity = {}
        for key, expression, bins, label in (
            ("hour", "hour", range(24), f"Час суток, {self.clock_label}"),
            (
                "weekday",
                "isodow",
                range(1, 8),
                f"День недели (1 — понедельник), {self.clock_label}",
            ),
        ):
            if key == "hour" and not self.hour_activity:
                activity[key] = {"status": "не применимо"}
                continue
            counts = dict(
                self.db.execute(f"""
                SELECT {expression}({UTC_TIME}), count(*) FROM current_events
                GROUP BY 1
            """).fetchall()
            )
            rows = [(index, counts.get(index, 0)) for index in bins]
            activity[key] = dict(rows)
            self.plot(rows, name, key, label, "События, шт.")
        return activity

    def export(self, verdict: dict, **extras) -> Path:
        if not self.ready:
            verdict = {key: (UNVERIFIED, self.summary["reason"]) for key in verdict}
        self.summary.update(extras)
        self.summary["verdict"] = {
            key: {"rating": rating, "reason": reason} for key, (rating, reason) in verdict.items()
        }
        path = self.output / "summary.json"
        write_json(path, self.summary)
        self.db.close()
        return path


def base_source_counts(db, user_level):
    events, actors, items = db.execute("""
        SELECT count(*), count(DISTINCT actor), count(DISTINCT item_id) FROM source
    """).fetchone()
    return {"events": events, "users" if user_level else "sessions": actors, "items": items}
