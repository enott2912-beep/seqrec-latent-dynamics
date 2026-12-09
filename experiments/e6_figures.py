"""Generate E6 figures from the completed server analysis."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables" / "e6_mamba4rec"
OUTPUT = ROOT / "docs" / "benchmarks" / "e6" / "figures"
DATASETS = {
    "easy": "easy", "normal": "normal", "hard": "hard",
    "yambda": "Yambda", "retailrocket": "RetailRocket", "mbd": "MBD-mini",
}
MODELS = {
    "mostpop": "MostPop", "decaypop": "DecayPop", "itemknn": "ItemKNN",
    "markov": "Markov", "gru4rec": "GRU4Rec", "sasrec": "SASRec", "mamba4rec": "Mamba4Rec",
}


def save(figure: plt.Figure, output: Path, name: str) -> None:
    figure.savefig(output / name, dpi=175, facecolor="white")
    plt.close(figure)


def model_ranks(tables: Path, output: Path) -> None:
    matrix = pd.read_csv(tables / "model_matrix.csv").dropna(subset="rank")
    models = [name for name in MODELS if name in set(matrix["model"])]
    datasets = [name for name in DATASETS if name in set(matrix["dataset"])]
    frame = matrix.pivot(index="model", columns="dataset", values="rank").loc[models, datasets]
    figure, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    image = axis.imshow(frame, cmap="Blues_r", vmin=1, vmax=len(models), aspect="auto")
    for (row, column), rank in np.ndenumerate(frame.to_numpy()):
        axis.text(column, row, f"{rank:g}".replace(".", ","), ha="center", va="center",
                  color="white" if rank <= 2 else "#0f172a")
    axis.set_xticks(range(len(datasets)), [DATASETS[name] for name in datasets])
    axis.set_yticks(range(len(models)), [MODELS[name] for name in models])
    axis.axvline(2.5, color="white", linewidth=3)
    axis.set_title("Ранги по NDCG@10 · первое место соответствует лучшей модели")
    figure.colorbar(image, ax=axis, label="Ранг", ticks=range(1, len(models) + 1))
    save(figure, output, "model-ranks.png")


def rank_transfer(tables: Path, output: Path) -> None:
    frame = pd.read_csv(tables / "kendall.csv")
    figure, axis = plt.subplots(figsize=(8.5, max(5, 0.34 * len(frame) + 1)), layout="constrained")
    positions = np.arange(len(frame))
    synthetic = {"easy", "normal", "hard"}
    same = frame["left"].isin(synthetic) == frame["right"].isin(synthetic)
    axis.hlines(positions, frame["ci_lower"], frame["ci_upper"],
                color=np.where(same, "#317584", "#7c4c9f"), linewidth=1.5)
    axis.scatter(frame["tau_b"], positions, color=np.where(same, "#317584", "#7c4c9f"), s=28)
    axis.axvline(0, color="#64748b", linestyle="--")
    axis.set_yticks(positions, [
        f"{DATASETS[row.left]} ↔ {DATASETS[row.right]}" for row in frame.itertuples()
    ])
    axis.invert_yaxis()
    axis.set(xlim=(-1.05, 1.05), title=f"Согласованность рангов · {frame['n_models'].iat[0]} моделей")
    axis.set_xlabel("Kendall τ-b · 95%-й бутстрэп-интервал по пользователям")
    axis.grid(axis="x", alpha=0.25)
    axis.set_axisbelow(True)
    save(figure, output, "rank-transfer.png")


def mamba_contrasts(tables: Path, output: Path) -> None:
    frame = pd.read_csv(tables / "claims_by_dataset.csv").query("model == 'mamba4rec'")
    if frame.empty:
        return
    labels = [DATASETS[name] for name in DATASETS]
    figure, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 4), layout="constrained")
    for axis, model in zip(axes, ("gru4rec", "sasrec"), strict=True):
        rows = frame.loc[frame["comparator"].eq(model)].set_index("dataset").loc[list(DATASETS)]
        pos = np.arange(len(rows))
        colors = np.where(rows["ci_lower"] > 0, "#20766c",
                          np.where(rows["ci_upper"] < 0, "#9a473f", "#64748b"))
        axis.hlines(pos, rows["ci_lower"], rows["ci_upper"], color=colors, linewidth=1.6)
        axis.scatter(rows["delta"], pos, color=colors, zorder=3)
        axis.axvline(0, color="#64748b", linestyle="--", linewidth=1)
        axis.set(xlabel="Разница NDCG@10", title=f"Mamba4Rec − {MODELS[model]}")
        axis.grid(axis="x", alpha=0.25)
    axes[0].set_yticks(np.arange(len(labels)), labels)
    axes[0].invert_yaxis()
    figure.suptitle("Парное сравнение с нейросетями · 95%-е интервалы по пользователям")
    save(figure, output, "mamba-contrasts.png")


def real_repeat_slices(tables: Path, output: Path) -> None:
    frame = pd.read_csv(tables / "slices.csv")
    frame = frame.loc[frame["slice"].isin(["target_seen", "target_outside_history"])]
    if frame.empty:
        return
    datasets = [name for name in ("yambda", "retailrocket", "mbd") if name in set(frame["dataset"])]
    models = [name for name in MODELS if name in set(frame["model"])]
    pos = np.arange(len(models))
    figure, axes = plt.subplots(
        1, len(datasets), sharey=True, figsize=(12, 4.3), layout="constrained", squeeze=False
    )
    for axis, name in zip(axes[0], datasets, strict=True):
        rows = frame.loc[frame["dataset"].eq(name)]
        scores = rows.pivot(index="model", columns="slice", values="ndcg@10").loc[models]
        axis.barh(pos - 0.18, scores["target_seen"], height=0.33, color="#317584",
                  label="Была во входной истории")
        axis.barh(pos + 0.18, scores["target_outside_history"], height=0.33, color="#94a3b8",
                  label="Вне входной истории")
        axis.set(title=DATASETS[name], xlabel="Средний NDCG@10")
        axis.grid(axis="x", alpha=0.25)
        axis.set_axisbelow(True)
    axes[0, 0].set_yticks(pos, [MODELS[name] for name in models])
    axes[0, 0].invert_yaxis()
    axes[0, 0].legend(loc="upper right", fontsize=8)
    figure.suptitle("Качество по типу тестовой цели · шкалы различаются между наборами")
    save(figure, output, "real-repeat-slices.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=TABLES)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model_ranks(args.tables, args.output)
    rank_transfer(args.tables, args.output)
    mamba_contrasts(args.tables, args.output)
    real_repeat_slices(args.tables, args.output)
