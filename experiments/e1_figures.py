"""Generate the figures for the E1 synthetic benchmark README."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import FixedLocator

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
FULL = TABLES / "e1_rtx5090_3seeds" / "e1_benchmark_3seeds"
GRID = TABLES / "e1_cpu_grid" / "e1_benchmark"
OUTPUT = ROOT / "docs" / "benchmarks" / "e1" / "figures"
MODELS = {
    "mostpop": "MostPop",
    "decaypop": "DecayPop",
    "markov": "Markov",
    "itemknn": "ItemKNN",
    "sessionknn": "SessionKNN",
    "hmm": "HMM",
    "gru4rec": "GRU4Rec",
    "sasrec": "SASRec",
}
COLORS = {"cpu": "#317584", "cuda": "#7c4c9f"}


def save(figure: plt.Figure, filename: str) -> None:
    figure.savefig(OUTPUT / filename, dpi=175, facecolor="white")
    plt.close(figure)


def paired_comparison() -> None:
    paired = pd.read_csv(FULL / "paired_vs_mostpop.csv")
    models = list(MODELS)[1:]
    positions = np.arange(len(models))
    figure, axes = plt.subplots(1, 3, figsize=(11.5, 4), sharey=True, layout="constrained")
    for axis, scenario in zip(axes, ("easy", "normal", "hard"), strict=True):
        frame = paired.loc[paired["scenario"] == scenario].set_index("model").loc[models]
        axis.axvline(0, color="#475569", linewidth=1.2)
        for position, (model, row) in enumerate(frame.iterrows()):
            color = COLORS["cuda" if model in ("gru4rec", "sasrec") else "cpu"]
            left, right = 100 * row[["ci_lower", "ci_upper"]]
            axis.hlines(position, left, right, color=color, linewidth=2)
            axis.scatter(100 * row["mean_delta"], position, color=color, s=35, zorder=3)
        axis.set_title(scenario)
        axis.grid(axis="x", alpha=0.25)
        axis.set_axisbelow(True)
    axes[0].set_yticks(positions, [MODELS[model] for model in models])
    axes[0].invert_yaxis()
    figure.suptitle("Разница с MostPop на одних и тех же тестовых целях")
    figure.supxlabel("Разница NDCG@10 × 100 · точка — среднее, линия — 95% интервал")
    save(figure, "paired-ndcg.png")


def search_time() -> None:
    runs = pd.read_csv(FULL / "runs_by_seed.csv")
    grouped = runs.groupby(["model", "device"])["search_sec"].agg(["min", "median", "max"])
    grouped = grouped.sort_values("median")
    figure, axis = plt.subplots(figsize=(8.5, 4.2), layout="constrained")
    names = []
    for position, ((model, device), row) in enumerate(grouped.iterrows()):
        axis.hlines(position, row["min"], row["max"], color=COLORS[device], linewidth=2.2)
        axis.scatter(row["median"], position, color=COLORS[device], s=40, zorder=3)
        names.append(f"{MODELS[model]} · {'GPU' if device == 'cuda' else 'CPU'}")
    axis.set_yticks(range(len(names)), names)
    axis.invert_yaxis()
    axis.set_xscale("log")
    axis.xaxis.set_major_locator(FixedLocator([0.5, 1, 3, 10, 30, 60, 300, 1800, 3600]))
    axis.set_xticklabels(["0,5 с", "1 с", "3 с", "10 с", "30 с", "1 мин", "5 мин", "30 мин", "1 ч"])
    axis.grid(axis="x", alpha=0.25)
    axis.set_axisbelow(True)
    axis.set_title("Подбор гиперпараметров на один прогон")
    axis.set_xlabel("Точка — медиана, линия — от минимума до максимума по 9 прогонам")
    save(figure, "search-time.png")


def factorial_grid() -> None:
    summary = pd.read_csv(GRID / "benchmark.csv")
    coverage = pd.read_csv(GRID / "coverage.csv")
    factors = (
        coverage[["scenario", "noise", "p_stay", "distinguishability"]]
        .drop_duplicates()
        .set_index("scenario")
        .sort_values(["distinguishability", "noise", "p_stay"])
    )
    scores = summary.loc[summary["metric"] == "ndcg@10"].pivot(
        index="scenario", columns="model", values="mean"
    )
    models = list(MODELS)[1:]
    delta = scores.sub(scores["mostpop"], axis=0).loc[factors.index, models] * 100
    ari = summary.loc[summary["metric"] == "history_state_ari"].set_index("scenario")["mean"]
    figure, (matrix, bars) = plt.subplots(
        1, 2, figsize=(11, 5), width_ratios=(4, 1), sharey=True, layout="constrained"
    )
    image = matrix.imshow(delta, cmap="PuOr", norm=TwoSlopeNorm(0, -13, 1), aspect="auto")
    for (row, column), value in np.ndenumerate(delta.to_numpy()):
        color = "white" if value < -7 or value > 0.6 else "#1f2937"
        label = f"{value:+.2f}" if abs(value) >= 0.005 else "0.00"
        matrix.text(column, row, label.replace(".", ","), ha="center", va="center", color=color)
    matrix.set_xticks(range(len(models)), [MODELS[model] for model in models], rotation=30, ha="right")
    labels = [
        f"{row.noise:.2f} / {row.p_stay:.2f} / {row.distinguishability:.2f}".replace(".", ",")
        for row in factors.itertuples()
    ]
    matrix.set_yticks(range(len(labels)), labels)
    matrix.set_ylabel("Шум / устойчивость / различимость")
    matrix.set_title("Разница NDCG@10 с MostPop × 100")
    figure.colorbar(image, ax=matrix, shrink=0.72, ticks=[-12, -6, 0, 1])

    values = ari.loc[factors.index].to_numpy()
    bars.barh(range(len(values)), values, color="#317584", height=0.6)
    for position, value in enumerate(values):
        bars.text(value + 0.02, position, f"{value:.2f}".replace(".", ","), va="center")
    bars.set_xlim(0, 1.08)
    bars.set_title("ARI у HMM")
    bars.set_xticks([0, 0.5, 1], ["0", "0,5", "1"])
    bars.grid(axis="x", alpha=0.25)
    bars.set_axisbelow(True)
    figure.suptitle("Компактная факторная сетка · 8 условий, по 5 seed")
    save(figure, "factorial-grid.png")


def main() -> None:
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    OUTPUT.mkdir(parents=True, exist_ok=True)
    paired_comparison()
    search_time()
    factorial_grid()


if __name__ == "__main__":
    main()
