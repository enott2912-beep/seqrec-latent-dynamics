"""Generate benchmark figures from the saved E5 tables."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables" / "e5_latent"
OUTPUT = ROOT / "docs" / "benchmarks" / "e5" / "figures"
SYNTHETIC = {"normal": "normal", "hard": "hard"}
REAL = {"yambda": "Yambda", "retailrocket": "RetailRocket"}


def save(figure: plt.Figure, name: str) -> None:
    figure.savefig(OUTPUT / name, dpi=175, facecolor="white")
    plt.close(figure)


def comparisons(
    frame: pd.DataFrame,
    datasets: dict[str, str],
    methods: dict[str, str],
    method_column: str,
    metric: str,
    title: str,
    xlabel: str,
    name: str,
    reference: float = 0.0,
) -> None:
    figure, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(10, 4),
                                layout="constrained")
    positions = np.arange(len(methods))
    for (dataset, label), axis, color in zip(
        datasets.items(), axes, ("#317584", "#7c4c9f"), strict=True
    ):
        panel = frame.loc[frame["dataset"] == dataset]
        axis.axvline(reference, color="#64748b", linestyle="--", linewidth=1)
        for position, method in zip(positions, methods, strict=True):
            scores = panel.loc[panel[method_column] == method, metric]
            axis.hlines(position, scores.min(), scores.max(), color=color, alpha=0.4)
            axis.scatter(scores, [position] * len(scores), s=27, color=color, alpha=0.55)
            axis.scatter(scores.mean(), position, marker="D", s=33, color=color, zorder=3)
        axis.set_title(label)
        axis.grid(axis="x", alpha=0.25)
        axis.set_axisbelow(True)
    axes[0].set_yticks(positions, list(methods.values()))
    axes[0].invert_yaxis()
    figure.suptitle(title)
    figure.supxlabel(xlabel)
    save(figure, name)


def pca() -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for axis, dataset in zip(axes, SYNTHETIC, strict=True):
        frame = pd.read_csv(TABLES / f"{dataset}_s42" / "pca.csv")
        for state, group in frame.groupby("state"):
            axis.scatter(group["pc1"], group["pc2"], s=10, alpha=0.5, label=str(state))
        axis.set(title=dataset, xlabel="PC1", ylabel="PC2")
        axis.legend(title="Состояние", fontsize=8)
    figure.suptitle("PCA тестовых представлений · seed 42 · компоненты из train")
    save(figure, "pca.png")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    comparisons(
        pd.read_csv(TABLES / "states.csv"), SYNTHETIC,
        {"linear_probe": "Линейный зонд", "kmeans": "k-means", "hmm_e2": "HMM из E2",
         "random": "Случайные метки", "majority": "Частое состояние"},
        "method", "ari", "Восстановление скрытых состояний",
        "ARI · круг — seed, ромб — среднее", "state-recovery.png",
    )
    comparisons(
        pd.read_csv(TABLES / "changepoints.csv"), SYNTHETIC,
        {"cosine": "Косинусная дистанция", "random": "Случайные сигналы", "no_change": "Без смен"},
        "method", "f1", "Детекция смен состояния с допуском ±3 события",
        "F1 · круг — seed, ромб — среднее", "changepoints.png",
    )
    comparisons(
        pd.read_csv(TABLES / "proxies.csv"), REAL,
        {"action_change": "Смена типа действия", "session_gap": "Пауза > 30 минут"},
        "proxy", "auc", "Связь косинусной дистанции с признаками на реальных данных",
        "ROC AUC · круг — seed, ромб — среднее", "real-proxies.png", reference=0.5,
    )
    pca()


if __name__ == "__main__":
    main()
