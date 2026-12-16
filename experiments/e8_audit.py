"""Audit E8 coverage and summarize available ranking and dynamics artifacts."""

import argparse
import json
from itertools import combinations, product
from pathlib import Path

import pandas as pd
from scipy.stats import kendalltau

REAL = ("mbd", "retailrocket", "yambda")
SYNTHETIC = ("easy", "normal", "hard")
CLASSIC = ("mostpop", "decaypop", "itemknn", "markov")
NEURAL = ("gru4rec", "sasrec", "mamba4rec", "prediction_switch", "prediction_switch_no_feedback")
TEMPORAL = ("sasrec_actions", "sasrec_time", "sasrec_shuffled", "sasrec_absolute_time")
SWITCH = NEURAL[-2:]
BALANCED = ("e8_signal", "e8_null")


def jobs():
    for name in (*REAL, *SYNTHETIC):
        models = CLASSIC + NEURAL + (("hmm",) if name in SYNTHETIC else ())
        for model in models:
            yield "main", name, model, None
    for name in SYNTHETIC:
        yield "extra", name, "sessionknn", None
    for name, model in product(BALANCED, ("mostpop", *SWITCH)):
        yield "extra", name, model, None
    for name, model, window in product(("normal", "hard"), ("mostpop", "hmm", "sasrec"), (5, 10, 20, 50, 100)):
        yield "extra", name, model, window
    for name, model in product(("retailrocket", "normal", "hard", "yambda"), TEMPORAL):
        group = "main" if name == "yambda" and model != TEMPORAL[-1] else "extra"
        yield group, name, model, None


def audit(main, extra, diagnostics, output):
    output.mkdir(parents=True, exist_ok=True)
    records, coverage, dynamics = [], [], []
    for group, dataset, model, window in jobs():
        seeds = range(42, 47) if dataset in REAL else range(142, 147)
        for seed in seeds:
            root = main if group == "main" else extra
            paths = sorted((root / "confirm" / dataset / model).glob(f"s{seed}_*/*/result.json"))
            paths = [path for path in paths if (
                path.parent.parent.name.endswith(f"_h{window}") if window else "_h" not in path.parent.parent.name
            )]
            key = dict(group=group, dataset=dataset, model=model, window=window, seed=seed)
            status = "missing" if not paths else "complete" if len(paths) == 1 else "ambiguous"
            coverage.append({**key, "status": status})
            if status != "complete":
                continue
            row = json.loads(paths[0].read_text())
            if (row["dataset"], row["model"], row["seed"]) != (dataset, model, seed):
                raise ValueError(f"Inconsistent run metadata in {paths[0]}")
            for policy, scores in row["tests"].items():
                records.append({**key, "policy": policy, "ndcg10": scores["ndcg@10"],
                                "n_targets": scores["n_targets"], "best_epoch": row.get("best_epoch"),
                                "epochs_completed": row.get("epochs_completed"),
                                "stopped_early": row.get("stopped_early"),
                                "late_at_cap": "best_epoch" in row and not row["stopped_early"]
                                and row["best_epoch"] > row["epochs_completed"] - 5})
            if "dynamics" in row or "fixed_history_states" in row:
                dynamics.append({**key, **{k: row[k] for k in ("dynamics", "fixed_history_states") if k in row}})
    for name in ("normal", "hard", "yambda", "retailrocket"):
        for seed in range(42, 47) if name in REAL else range(142, 147):
            path = diagnostics / f"{name}_s{seed}" / "done.json"
            key = dict(group="e5", dataset=name, model="sasrec", window=None, seed=seed)
            coverage.append({**key, "status": "complete" if path.is_file() else "missing"})
            if path.is_file():
                dynamics.append({**key, **json.loads(path.read_text())})
    pd.DataFrame(coverage).to_csv(output / "coverage.csv", index=False)
    (output / "dynamics.json").write_text(json.dumps(dynamics, ensure_ascii=False, indent=2) + "\n")
    scores = pd.DataFrame(records)
    scores.to_csv(output / "by_seed.csv", index=False)
    rows = []
    common = CLASSIC + NEURAL
    if not scores.empty:
        selected = scores.query("group == 'main' and policy == 'next' and model in @common")
        for (domain, model), group in selected.groupby(["dataset", "model"]):
            if group["seed"].nunique() == 5:
                rows.append(dict(dataset=domain, model=model, mean=group["ndcg10"].mean()))
    complete = pd.DataFrame(rows, columns=["dataset", "model", "mean"])
    matrix = complete.pivot(index="dataset", columns="model", values="mean").reindex(columns=list(common))
    matrix.to_csv(output / "model_matrix.csv")
    pairs = []
    for a, b in combinations(matrix.dropna().index, 2):
        tau = kendalltau(matrix.loc[a], matrix.loc[b]).statistic
        pairs.append(dict(dataset_a=a, dataset_b=b, models=len(common), kendall_tau_b=tau))
    pd.DataFrame(pairs, columns=["dataset_a", "dataset_b", "models", "kendall_tau_b"]).to_csv(
        output / "rank_transfer_points.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, required=True)
    parser.add_argument("--extra", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audit(args.main, args.extra, args.diagnostics, args.out)


if __name__ == "__main__":
    main()
