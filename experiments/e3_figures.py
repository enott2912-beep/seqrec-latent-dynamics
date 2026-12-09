"""Generate E3 benchmark figures from the downloaded E3 and E2 tables."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
E3 = TABLES / "e3_features"
OUTPUT = ROOT / "docs" / "benchmarks" / "e3" / "figures"
VARIANTS = {
    "items": "Только элементы",
    "actions": "+ Тип действия",
    "gaps": "+ Интервалы",
    "absolute_time": "+ Абсолютное время",
    "shuffled_gaps": "+ Перемешанные интервалы",
}
DIFFERENCES = {
    "actions": "Действия − элементы",
    "gaps": "Настоящие Δt − действия",
    "absolute_time": "Абс. время − настоящие Δt",
    "shuffled_gaps": "Перемешанные Δt − действия",
    "gaps_vs_shuffle": "Настоящие Δt − перемешанные",
}
SCENARIOS = {"normal": "#317584", "hard": "#7c4c9f"}


def save(figure: plt.Figure, name: str) -> None:
    figure.savefig(OUTPUT / name, dpi=175, facecolor="white")
    plt.close(figure)


def paired_plot(values: pd.DataFrame, labels: dict[str, str], title: str, name: str) -> None:
    figure, axes = plt.subplots(1, 2, sharey=True, figsize=(11.5, 4), layout="constrained")
    positions = np.arange(len(labels))
    for (scenario, color), axis in zip(SCENARIOS.items(), axes, strict=True):
        frame = values.loc[scenario, list(labels)] * 100
        axis.axvline(0, color="#64748b", linewidth=1)
        for position, (_, scores) in zip(positions, frame.items(), strict=True):
            axis.hlines(position, scores.min(), scores.max(), color=color, alpha=0.35)
            axis.scatter(scores, np.full(len(scores), position), color=color, alpha=0.5, s=22)
        axis.scatter(frame.mean(), positions, color=color, marker="D", s=38, label="Среднее")
        axis.set_title(scenario)
        axis.grid(axis="x", alpha=0.25)
        axis.set_axisbelow(True)
        axis.legend(loc="best")
    axes[0].set_yticks(positions, list(labels.values()))
    axes[0].invert_yaxis()
    figure.suptitle(title)
    figure.supxlabel("Разница NDCG@10 × 100 · круглые точки — отдельные seed")
    save(figure, name)


def fit_time(runs: pd.DataFrame) -> None:
    figure, axis = plt.subplots(figsize=(8, 3.8), layout="constrained")
    trained = runs.dropna(subset=["fit_sec"])
    variants = [variant for variant in VARIANTS if variant != "items"]
    for row, variant in enumerate(variants):
        minutes = trained.loc[trained["variant"] == variant, "fit_sec"] / 60
        axis.hlines(row, minutes.min(), minutes.max(), color="#317584", linewidth=2)
        axis.scatter(minutes.median(), row, color="#317584", s=36, zorder=3)
    axis.set_yticks(range(len(variants)), [VARIANTS[variant] for variant in variants])
    axis.invert_yaxis()
    axis.grid(axis="x", alpha=0.25)
    axis.set_axisbelow(True)
    axis.set_title("Время обучения SASRec на RTX 5090")
    axis.set_xlabel("Минуты · точка — медиана, линия — диапазон 10 прогонов")
    save(figure, "fit-time.png")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(E3 / "runs_by_seed.csv")
    quality = runs.pivot(index=["scenario", "seed"], columns="variant", values="ndcg@10")
    mostpop = pd.read_csv(TABLES / "e2_history" / "mostpop.csv").set_index(["scenario", "seed"])
    paired_plot(
        quality.sub(mostpop["ndcg@10"], axis="index"),
        VARIANTS,
        "Разница с MostPop на одинаковых тестовых целях",
        "vs-mostpop.png",
    )
    deltas = pd.read_csv(E3 / "paired_deltas.csv").set_index(["scenario", "seed"])
    paired_plot(deltas, DIFFERENCES, "Вклад признаков в NDCG@10", "feature-deltas.png")
    fit_time(runs)


if __name__ == "__main__":
    main()
