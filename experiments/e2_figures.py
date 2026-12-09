"""Generate the E2 benchmark figures from the completed history sweeps."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables" / "e2_history"
OUTPUT = ROOT / "docs" / "benchmarks" / "e2" / "figures"
LENGTHS = (5, 10, 20, 50, 100)
SCENARIOS = ("normal", "hard")
MODELS = {"hmm": ("HMM", "#317584"), "sasrec": ("SASRec", "#7c4c9f")}


def save(figure: plt.Figure, name: str) -> None:
    figure.savefig(OUTPUT / name, dpi=175, facecolor="white")
    plt.close(figure)


def format_history_axis(axis: plt.Axes) -> None:
    axis.set_xscale("log")
    axis.set_xticks(LENGTHS, [str(length) for length in LENGTHS])
    axis.set_xlabel("Лимит истории, события")
    axis.grid(alpha=0.25)
    axis.set_axisbelow(True)


def quality(summary: pd.DataFrame, baselines: pd.DataFrame) -> None:
    figure, axes = plt.subplots(2, 2, layout="constrained", figsize=(10, 7))
    for scenario, (ranking, states) in zip(SCENARIOS, axes, strict=True):
        group = summary[summary["scenario"] == scenario]
        baseline = baselines.loc[baselines["scenario"] == scenario, "ndcg@10"].mean()
        ranking.axhline(baseline, linestyle="--", color="#64748b", label="MostPop")
        for model, (label, color) in MODELS.items():
            curve = group[group["model"] == model]
            ranking.errorbar(
                curve["history_length"], curve["ndcg_mean"], yerr=curve["ndcg_sd"],
                label=label, color=color, marker="o", capsize=3,
            )
        hmm = group[group["model"] == "hmm"]
        states.errorbar(
            hmm["history_length"], hmm["ari_mean"], yerr=hmm["ari_sd"],
            color=MODELS["hmm"][1], marker="o", capsize=3,
        )
        ranking.set(title=f"{scenario} · ранжирование", ylabel="NDCG@10")
        states.set(title=f"{scenario} · скрытые состояния", ylabel="ARI · HMM")
        ranking.legend(loc="best")
        for axis in (ranking, states):
            format_history_axis(axis)
    figure.suptitle("Качество по длине истории · среднее и стандартное отклонение по пяти seed")
    save(figure, "history-quality.png")


def paired_history(runs: pd.DataFrame) -> None:
    figure, axes = plt.subplots(2, 2, layout="constrained", figsize=(10, 7))
    for scenario, row in zip(SCENARIOS, axes, strict=True):
        for (model, (label, color)), axis in zip(MODELS.items(), row, strict=True):
            group = runs.loc[(runs["scenario"] == scenario) & (runs["model"] == model)]
            curves = group.pivot(
                index="history_length", columns="seed", values="ndcg_delta_vs_l5"
            ) * 100
            axis.axhline(0, color="#64748b", linewidth=1)
            for _, seed in curves.items():
                axis.plot(seed.index, seed, color=color, alpha=0.26, linewidth=1, marker=".")
            axis.plot(curves.index, curves.mean(axis=1), color=color, marker="o", linewidth=2)
            axis.set(title=f"{scenario} · {label}", ylabel="Δ NDCG@10 × 100")
            format_history_axis(axis)
    figure.suptitle("Парная разница относительно 5 событий · тонкие линии — отдельные seed")
    save(figure, "paired-history.png")


def availability(coverage: pd.DataFrame, runs: pd.DataFrame) -> None:
    figure, (reach, timing) = plt.subplots(1, 2, layout="constrained", figsize=(10, 4))
    for scenario, color in zip(SCENARIOS, ("#317584", "#a45f3b"), strict=True):
        group = coverage.loc[coverage["scenario"] == scenario]
        fractions = group.groupby("history_length")["at_least_limit"].mean()
        reach.plot(fractions.index, fractions, marker="o", label=scenario, color=color)
        hmm = runs.loc[(runs["scenario"] == scenario) & (runs["model"] == "hmm")]
        seconds = hmm.groupby("history_length")["evaluation_sec"].median()
        timing.plot(seconds.index, seconds, marker="o", label=scenario, color=color)
    reach.set(title="Доступная история", ylabel="Доля тестовых пользователей", ylim=(0, 1.07))
    reach.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    timing.set(title="Время оценки HMM", ylabel="Медиана по seed, секунды")
    for axis in (reach, timing):
        format_history_axis(axis)
        axis.legend()
    save(figure, "history-coverage.png")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(TABLES / "runs_by_seed.csv")
    quality(pd.read_csv(TABLES / "history_length.csv"), pd.read_csv(TABLES / "mostpop.csv"))
    paired_history(runs)
    availability(pd.read_csv(TABLES / "history_coverage.csv"), runs)


if __name__ == "__main__":
    main()
