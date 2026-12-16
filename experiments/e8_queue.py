"""Run deadline-prioritized E8 sweeps with independent, logged GPU lanes."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from itertools import product
from pathlib import Path

from experiments.e8_control import ABSOLUTE_TIME, BALANCED, MODELS, REAL
from experiments.e8_oracle import SEEDS

SWITCH = MODELS[:2]
GRID = tuple(product((0.001, 0.0003, 0.003), (0.1, 0.0)))
REAL_SEEDS = (42, 43, 44, 45, 46)


def work(root, dataset, model, seed, epochs, lr, dropout, *, tune, deadline, history=None):
    if datetime.now(deadline.tzinfo) >= deadline:
        return None
    phase = "tune" if tune else "confirm"
    cell = root / phase / dataset / model / f"s{seed}_e{epochs}_lr{lr:g}_d{dropout:g}"
    if history is not None:
        cell = cell.parent / f"{cell.name}_h{history}"
    cell.mkdir(parents=True, exist_ok=True)
    records = list(cell.glob("*/result.json"))
    if records:
        return json.loads(records[0].read_text())
    command = [
        sys.executable, "-m", "experiments.e8_control", "--dataset", dataset,
        "--model", model, "--seed", str(seed), "--epochs", str(epochs),
        "--lr", str(lr), "--dropout", str(dropout), "--out", str(cell),
    ]
    if history is not None:
        command.extend(("--history", str(history)))
    if model in (*MODELS, ABSOLUTE_TIME):
        command.extend(("--device", "cuda"))
    else:
        command.extend(("--device", "cpu"))
    if tune:
        command.append("--validation-only")
    print("START", phase, dataset, model, seed, epochs, lr, dropout, flush=True)
    with (cell / "worker.log").open("a") as log:
        output = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
    if output.returncode:
        print("FAILED", cell, output.returncode, flush=True)
        return None
    record, = cell.glob("*/result.json")
    print("DONE", cell, flush=True)
    return json.loads(record.read_text())


def sweep(root, dataset, model, deadline):
    seeds = REAL_SEEDS if dataset in REAL else SEEDS
    # The MBD continuation responds directly to the historical epoch cap.
    if dataset == "mbd" and model in SWITCH:
        work(root, dataset, model, seeds[0], 60, 0.001, 0.1, tune=True, deadline=deadline)
    candidates = [
        work(root, dataset, model, seeds[0], 30, lr, dropout, tune=True, deadline=deadline)
        for lr, dropout in GRID
    ]
    if any(candidate is None for candidate in candidates):
        return
    finalists = sorted(candidates, key=lambda row: row["validation"]["ndcg@10"], reverse=True)[:2]
    extended = [
        work(
            root, dataset, model, seeds[0], 60, candidate["lr"], candidate["parameters"]["dropout"],
            tune=True, deadline=deadline,
        )
        for candidate in finalists
    ]
    if any(candidate is None for candidate in extended):
        return
    best = max(extended, key=lambda row: row["validation"]["ndcg@10"])
    cap = 120 if best["best_epoch"] > best["epochs_completed"] - 5 and not best["stopped_early"] else 60
    for seed in seeds:
        work(
            root, dataset, model, seed, cap, best["lr"], best["parameters"]["dropout"],
            tune=False, deadline=deadline,
        )


def supplemental(root, lane, deadline):
    if lane == "extra-cpu":
        for dataset, model, history in (
            *((dataset, "sessionknn", None) for dataset in ("easy", "normal", "hard")),
            *((dataset, "mostpop", None) for dataset in BALANCED),
            *product(("normal", "hard"), ("mostpop", "hmm"), (5, 10, 20, 50, 100)),
        ):
            for seed in SEEDS:
                work(root, dataset, model, seed, 1, 0.001, 0.1, tune=False,
                     deadline=deadline, history=history)
        return
    index = int(lane[-1])
    temporal = [
        (dataset, model, None)
        for dataset in ("retailrocket", "normal", "hard", "yambda")
        for model in (*MODELS[5:], ABSOLUTE_TIME)
        if dataset != "yambda" or model == ABSOLUTE_TIME
    ]
    balanced = [(dataset, model, None) for dataset in BALANCED for model in SWITCH]
    history_cells = list(product(("normal", "hard"), ("sasrec",), (5, 10, 20, 50, 100)))
    cells = balanced[index::2] + temporal[index::2] + history_cells[index::2]
    selected = []
    for dataset, model, history in cells:
        if datetime.now(deadline.tzinfo) >= deadline:
            return
        seeds = REAL_SEEDS if dataset in REAL else SEEDS
        options = dict(deadline=deadline, history=history)
        candidates = [
            work(root, dataset, model, seeds[0], 60, lr, 0.1, tune=True, **options)
            for lr in (0.001, 0.0003)
        ]
        if any(candidate is None for candidate in candidates):
            continue
        best = max(candidates, key=lambda row: row["validation"]["ndcg@10"])
        cap = 120 if best["best_epoch"] > best["epochs_completed"] - 5 and not best["stopped_early"] else 60
        work(root, dataset, model, seeds[0], cap, best["lr"], 0.1, tune=False, **options)
        selected.append((dataset, model, seeds[1:], cap, best["lr"], options))
    for dataset, model, seeds, cap, lr, options in selected:
        for seed in seeds:
            work(root, dataset, model, seed, cap, lr, 0.1, tune=False, **options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/tables/e8_control"))
    parser.add_argument("--lane", choices=("0", "1", "baseline", "extra-0", "extra-1", "extra-cpu", "compare-0", "compare-1", "fast-0", "fast-1"), required=True)
    parser.add_argument("--deadline", required=True, type=datetime.fromisoformat)
    parser.add_argument("--switch-only", action="store_true")
    args = parser.parse_args()
    if args.deadline.utcoffset() is None:
        parser.error("--deadline must include UTC offset")
    if args.lane.startswith("extra-"):
        supplemental(args.out, args.lane, args.deadline)
        return
    if args.lane == "baseline":
        tasks = (
            (dataset, model, seed)
            for dataset in (*REAL, "normal", "hard", "easy")
            for model in ("mostpop", "decaypop", "itemknn", "markov", "hmm")
            for seed in (REAL_SEEDS if dataset in REAL else SEEDS)
        )
        for dataset, model, seed in tasks:
            # HMM's study comparator is the synthetic model with known labels.
            if model == "hmm" and dataset in REAL:
                continue
            work(args.out, dataset, model, seed, 1, 0.001, 0.1, tune=False, deadline=args.deadline)
        return

    comparisons = [(dataset, model) for dataset in (*REAL, "normal", "hard", "easy") for model in MODELS[2:5]]
    if args.lane.startswith("fast-"):
        index = int(args.lane[-1])
        priority = [
            ("yambda", "mamba4rec"), ("retailrocket", "mamba4rec"),
            ("yambda", "gru4rec"), ("retailrocket", "sasrec"),
            ("yambda", "sasrec"), ("retailrocket", "gru4rec"),
        ]
        for dataset, model in (priority + list(reversed(comparisons[9:])))[index::2]:
            if datetime.now(args.deadline.tzinfo) >= args.deadline:
                break
            sweep(args.out, dataset, model, args.deadline)
        return
    if args.lane.startswith("compare-"):
        index = int(args.lane[-1])
        cells = comparisons[index::2]
        if index == 1:
            cells.extend(("yambda", model) for model in MODELS[5:])
        for dataset, model in cells:
            if datetime.now(args.deadline.tzinfo) >= args.deadline:
                break
            sweep(args.out, dataset, model, args.deadline)
        return

    index = int(args.lane)
    switch_model = SWITCH[index]
    # Run the long MBD diagnostics before any architecture sweep. Lower-LR
    # real pilots and compact synthetic anchors get an early slot too.
    anchors = [
        ("mbd", 42, 60, 0.001),
        ("normal", SEEDS[0], 30, 0.001),
        ("retailrocket", 42, 30, 0.0003),
        ("yambda", 42, 30, 0.0003),
    ]
    for dataset, seed, epochs, lr in anchors:
        work(args.out, dataset, switch_model, seed, epochs, lr, 0.1, tune=True, deadline=args.deadline)
    cells = [(dataset, switch_model) for dataset in (*REAL, "normal", "hard", "easy")]
    if not args.switch_only:
        cells.extend(comparisons[index::2])
    if index == 1 and not args.switch_only:
        cells.extend(("yambda", model) for model in MODELS[5:])
    for dataset, model in cells:
        if datetime.now(args.deadline.tzinfo) >= args.deadline:
            break
        sweep(args.out, dataset, model, args.deadline)


if __name__ == "__main__":
    main()
