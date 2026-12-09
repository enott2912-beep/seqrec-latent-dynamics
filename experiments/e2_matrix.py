"""Run the full E2 history sweep and aggregate its completed cells."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import pandas as pd

from src.common.config import load_config
from src.common.paths import resolve_path

CONFIG = "configs/experiments/e2_history.yaml"
PILOT = ("normal", 42)


def cell_summary(tables: Path, model: str, lengths: list[int]) -> pd.DataFrame:
    summary = pd.read_csv(tables / f"{model}.csv")
    if summary["history_length"].tolist() != lengths or set(summary["model"]) != {model}:
        raise ValueError(f"Incomplete sweep in {tables / f'{model}.csv'}")
    return summary


def build_report(cells: dict[tuple[str, int], Path], tables: Path, lengths: list[int]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs, controls, coverage = [], [], []
    for (preset, seed), directory in cells.items():
        control = pd.read_csv(directory / "mostpop.csv")
        if len(control) != 1 or control["model"].iat[0] != "mostpop":
            raise ValueError(f"Invalid MostPop control in {directory}")
        available = pd.read_csv(directory / "history_coverage.csv")
        if available["history_length"].tolist() != lengths:
            raise ValueError(f"Invalid history coverage in {directory}")
        keys = {"scenario": preset, "seed": seed}
        controls.append(control.assign(**keys))
        coverage.append(available.assign(**keys))
        for model in ("hmm", "sasrec"):
            summary = cell_summary(directory, model, lengths)
            if not summary["n_test_users"].eq(control["n_test_users"].iat[0]).all():
                raise ValueError(f"Test cohort size changed in {directory / f'{model}.csv'}")
            runs.append(summary.assign(**keys, ndcg_delta_vs_mostpop=(
                summary["ndcg@10"] - control["ndcg@10"].iat[0]
            ), ndcg_delta_vs_l5=summary["ndcg@10"] - summary["ndcg@10"].iat[0]))

    by_seed = pd.concat(runs, ignore_index=True)
    baselines = pd.concat(controls, ignore_index=True)
    availability = pd.concat(coverage, ignore_index=True)
    summary = by_seed.groupby(["scenario", "model", "history_length"]).agg(
        n_seeds=("seed", "size"),
        ndcg_mean=("ndcg@10", "mean"),
        ndcg_sd=("ndcg@10", "std"),
        ari_mean=("state_ari", "mean"),
        ari_sd=("state_ari", "std"),
        delta_vs_mostpop=("ndcg_delta_vs_mostpop", "mean"),
        delta_vs_l5=("ndcg_delta_vs_l5", "mean"),
    ).reset_index()
    by_seed.to_csv(tables / "runs_by_seed.csv", index=False)
    summary.to_csv(tables / "history_length.csv", index=False)
    baselines.to_csv(tables / "mostpop.csv", index=False)
    availability.to_csv(tables / "history_coverage.csv", index=False)

    presets = list(summary["scenario"].unique())
    fig, axes = plt.subplots(len(presets), 2, layout="constrained", figsize=(10, 7))
    notes = []
    for preset, (rank, states) in zip(presets, axes, strict=True):
        group = summary[summary["scenario"] == preset]
        baseline = baselines.loc[baselines["scenario"] == preset, "ndcg@10"].mean()
        rank.axhline(baseline, linestyle="--", color="#64748b", label="MostPop")
        best = []
        for model, label in (("sasrec", "SASRec"), ("hmm", "HMM")):
            curve = group[group["model"] == model]
            rank.errorbar(
                curve["history_length"], curve["ndcg_mean"], yerr=curve["ndcg_sd"],
                label=label, marker="o", capsize=3,
            )
            row = curve.loc[curve["ndcg_mean"].idxmax()]
            best.append(
                f"{label} достигает {row.ndcg_mean:.4f} при L={int(row.history_length)}"
            )
        hmm = group[group["model"] == "hmm"]
        states.errorbar(
            hmm["history_length"], hmm["ari_mean"], yerr=hmm["ari_sd"],
            color="#317584", marker="o", capsize=3,
        )
        fractions = availability[availability["scenario"] == preset].groupby(
            "history_length"
        )["at_least_limit"].mean()
        rank.set(title=preset, ylabel="NDCG@10")
        states.set(title=preset, ylabel="ARI · HMM")
        rank.legend()
        for axis in (rank, states):
            axis.set_xscale("log")
            axis.set_xticks(lengths, [f"{limit}\n{fractions[limit]:.0%}" for limit in lengths])
            axis.set_xlabel("Лимит истории и доля пользователей с такой длиной")
            axis.grid(alpha=0.25)
        notes.append(
            f"- **{preset}**. {'. '.join(best)}. MostPop даёт {baseline:.4f}. "
            f"Для HMM ARI меняется с {hmm['ari_mean'].iat[0]:.4f} при L={lengths[0]} "
            f"до {hmm['ari_mean'].iat[-1]:.4f} при L={lengths[-1]}."
        )
    fig.suptitle("E2 · Длина истории · среднее и стандартное отклонение по seed")
    fig.savefig(tables / "history_length.png", dpi=170)
    plt.close(fig)
    (tables / "README.md").write_text(
        "# E2. Влияние длины истории\n\n"
        f"Готово {len(by_seed)} оценок на двух сценариях и пяти seed. "
        "Каждую модель обучали один раз на сочетание сценария и seed. "
        "На тесте менялся лимит истории при фиксированных целях. "
        "MostPop взят из E1 для тех же целей.\n\n"
        "![NDCG@10 и ARI](history_length.png)\n\n"
        + "\n".join(notes)
        + "\n\nНа графике показаны средние и стандартные отклонения по seed. "
        "Под каждым лимитом указана средняя доля пользователей, "
        "у которых доступно хотя бы столько событий.\n\n"
        "[Сводка](history_length.csv) · [Результаты по seed](runs_by_seed.csv)\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor-tables", type=Path)
    parser.add_argument("--gpu", action="append", default=[])
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    config = load_config(CONFIG)
    exp = config["experiment"]
    paths = {name: resolve_path(config["paths"][name]) for name in (
        "runs", "tables", "checkpoints"
    )}
    tables = paths["tables"]
    tables.mkdir(parents=True, exist_ok=True)
    lengths = exp["history_lengths"]
    cells = {
        (preset, seed): (
            resolve_path("results/tables/e2_history_pilot")
            if (preset, seed) == PILOT else tables / f"{preset}_s{seed}"
        )
        for preset, seed in product(exp["presets"], exp["seeds"])
    }
    if args.report_only:
        build_report(cells, tables, lengths)
        return
    if not args.anchor_tables or not args.gpu or len(set(args.gpu)) != len(args.gpu):
        parser.error("Supply --anchor-tables and at least one distinct --gpu")
    references = {}
    for preset, seed in cells:
        (reference,) = args.anchor_tables.glob(
            f"*/e1_per_user/synthetic__mostpop__{preset}__s{seed}__*.csv"
        )
        references[preset, seed] = reference.resolve()
    for model in exp["models"]:
        cell_summary(cells[PILOT], model, lengths)

    def run_cell(preset: str, seed: int, gpu: str) -> None:
        directory = cells[preset, seed]
        directory.mkdir(parents=True, exist_ok=True)
        tag = directory.name
        params = exp["scenario_parameters"][preset]
        options = {
            "experiment.presets": f"[{preset}]",
            "experiment.seeds": f"[{seed}]",
            "experiment.classic.hmm.n_states": params["n_states"],
            "experiment.neural.sasrec.dropout": params["dropout"],
            "experiment.e1_validation_reference.hmm": params["hmm_reference"],
            "experiment.e1_validation_reference.sasrec": params["sasrec_reference"],
            **{f"paths.{name}": root / tag for name, root in paths.items()},
        }
        command = [sys.executable, "-m", "experiments.e2_history", "--config", CONFIG]
        for key, value in options.items():
            command.extend(("--set", f"{key}={value}"))

        def worker(name: str, visible: str, *arguments: str) -> None:
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": visible}
            with (directory / f"{name}.log").open("a", encoding="utf-8") as log:
                subprocess.run(
                    [*command, *arguments], stdout=log, stderr=subprocess.STDOUT,
                    env=env, check=True,
                )

        remaining = [model for model in exp["models"] if not (directory / f"{model}.csv").exists()]
        if remaining:
            worker("prepare", "", "--prepare-only", "--mostpop-per-user",
                   str(references[preset, seed]))
            print(f"{tag}: starting {', '.join(remaining)} on GPU {gpu} and/or CPU", flush=True)
            with ThreadPoolExecutor(max_workers=2) as pool:
                tasks = [
                    pool.submit(worker, model, gpu if model == "sasrec" else "", "--model", model)
                    for model in remaining
                ]
                for task in tasks:
                    task.result()
        for model in exp["models"]:
            cell_summary(directory, model, lengths)
        print(f"{tag}: complete", flush=True)

    def run_lane(gpu: str, assigned: list[tuple[str, int]]) -> list[str]:
        failures = []
        for preset, seed in assigned:
            try:
                run_cell(preset, seed, gpu)
            except Exception as exc:
                message = f"{preset}_s{seed}: {exc}"
                print(message, file=sys.stderr, flush=True)
                failures.append(message)
        return failures

    pending = [cell for cell in cells if cell != PILOT]
    with ThreadPoolExecutor(max_workers=len(args.gpu)) as pool:
        jobs = [
            pool.submit(run_lane, gpu, pending[index::len(args.gpu)])
            for index, gpu in enumerate(args.gpu)
        ]
        failures = [failure for job in jobs for failure in job.result()]
    if failures:
        raise SystemExit(f"{len(failures)} E2 cells failed. See the cell logs.")
    build_report(cells, tables, lengths)
    print(f"E2 complete. Report: {tables / 'README.md'}", flush=True)


if __name__ == "__main__":
    main()
