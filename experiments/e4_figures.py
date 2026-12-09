"""Generate E4 benchmark figures from the downloaded server artifacts."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables" / "e4_real"
OUTPUT = ROOT / "docs" / "benchmarks" / "e4" / "figures"
DATASETS = {"yambda": ("Yambda", "#317584"), "retailrocket": ("RetailRocket", "#7c4c9f")}
MODELS = {
    "mostpop": "MostPop",
    "decaypop": "DecayPop",
    "itemknn": "ItemKNN",
    "markov": "Markov",
    "gru4rec": "GRU4Rec",
    "sasrec": "SASRec",
    "sasrec_actions": "SASRec + действия",
    "sasrec_time": "SASRec + действия + Δt",
    "sasrec_shuffled": "SASRec + действия + перем. Δt",
}
CONTRASTS = {
    "Действия − элементы": ("sasrec_actions", "sasrec"),
    "Настоящие Δt − действия": ("sasrec_time", "sasrec_actions"),
    "Настоящие Δt − перемешанные": ("sasrec_time", "sasrec_shuffled"),
}


def save(figure: plt.Figure, name: str) -> None:
    figure.savefig(OUTPUT / name, dpi=175, facecolor="white")
    plt.close(figure)


def ranking(summary: pd.DataFrame) -> None:
    figure, axes = plt.subplots(1, 2, layout="constrained", figsize=(13, 4.8))
    for (dataset, (label, color)), axis in zip(DATASETS.items(), axes, strict=True):
        frame = summary.loc[summary["dataset"] == dataset].sort_values("rank")
        positions = np.arange(len(frame))
        axis.axvline(0, color="#64748b", linewidth=1)
        axis.hlines(positions, frame["delta_ci_lower"], frame["delta_ci_upper"], color=color)
        axis.scatter(frame["mean_delta"], positions, color=color, s=31, zorder=3)
        axis.set_yticks(positions, [MODELS[model] for model in frame["model"]])
        axis.invert_yaxis()
        axis.set_title(label)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.grid(axis="x", alpha=0.25)
        axis.set_axisbelow(True)
    figure.suptitle("Качество относительно MostPop · внутри каждого набора")
    figure.supxlabel("Разница NDCG@10 · точка — среднее, линия — 95%-й t-интервал по seed")
    save(figure, "vs-mostpop.png")


def features(runs: pd.DataFrame) -> None:
    quality = runs.pivot(index=["dataset", "seed"], columns="model", values="ndcg@10")
    figure, axes = plt.subplots(1, 2, sharey=True, layout="constrained", figsize=(11.5, 3.8))
    positions = np.arange(len(CONTRASTS))
    for (dataset, (label, color)), axis in zip(DATASETS.items(), axes, strict=True):
        frame = quality.loc[dataset]
        axis.axvline(0, color="#64748b", linewidth=1)
        for position, (left, right) in zip(positions, CONTRASTS.values(), strict=True):
            scores = frame[left] - frame[right]
            axis.hlines(position, scores.min(), scores.max(), color=color, alpha=0.4)
            axis.scatter(scores, [position] * len(scores), color=color, alpha=0.5)
            axis.scatter(scores.mean(), position, marker="D", color=color, zorder=3)
        axis.set_title(label)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.grid(axis="x", alpha=0.25)
        axis.set_axisbelow(True)
    axes[0].set_yticks(positions, list(CONTRASTS))
    axes[0].invert_yaxis()
    figure.suptitle("Вклад признаков SASRec · парные сравнения по seed")
    figure.supxlabel("Разница NDCG@10 · круг — seed, ромб — среднее")
    save(figure, "feature-deltas.png")


def repeats(slices: pd.DataFrame) -> None:
    figure, axes = plt.subplots(1, 2, sharey=True, layout="constrained", figsize=(10, 4.3))
    models = ["mostpop", "markov", "gru4rec", "sasrec"]
    positions = np.arange(len(models))
    for (dataset, (label, color)), axis in zip(DATASETS.items(), axes, strict=True):
        frame = slices.loc[(slices["dataset"] == dataset) & (slices["slice"] == "target_seen")]
        quality = frame.groupby(["model", "value"])["ndcg@10"].mean().unstack().loc[models]
        axis.barh(positions - 0.18, quality[False], height=0.34, color="#94a3b8",
                  label="Вне истории")
        axis.barh(positions + 0.18, quality[True], height=0.34, color=color,
                  label="Был в истории")
        axis.set(title=label, xlabel="Средний NDCG@10")
        axis.grid(axis="x", alpha=0.25)
        axis.set_axisbelow(True)
        axis.legend()
    axes[0].set_yticks(positions, [MODELS[model] for model in models])
    axes[0].invert_yaxis()
    figure.suptitle("Качество для повторных и остальных тестовых целей")
    save(figure, "repeat-targets.png")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    ranking(pd.read_csv(TABLES / "e4_by_domain.csv"))
    features(pd.read_csv(TABLES / "e4_real.csv"))
    repeats(pd.read_csv(TABLES / "cohort_slices.csv"))


if __name__ == "__main__":
    main()
