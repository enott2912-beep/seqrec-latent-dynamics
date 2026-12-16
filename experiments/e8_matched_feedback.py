"""Measure retrained feedback ablation with the full model's training settings."""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from experiments.e8_queue import REAL_SEEDS, SEEDS, SWITCH, work

ROOT = Path("results/tables/e8_control")
OUTPUT = Path("results/tables/e8_matched_feedback")


def record(root, dataset, model, seed):
    paths = sorted((root / "confirm" / dataset / model).glob(f"s{seed}_*/*/result.json"))
    if not paths:
        return None
    path, = paths
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", required=True,
                        choices=("mbd", "retailrocket", "yambda", "normal", "hard", "easy",
                                 "e8_signal", "e8_null"))
    parser.add_argument("--deadline", required=True, type=datetime.fromisoformat)
    args = parser.parse_args()
    if args.deadline.utcoffset() is None:
        parser.error("--deadline must include UTC offset")
    queue = [
        (dataset, seed) for dataset in args.datasets
        for seed in (REAL_SEEDS if dataset in ("mbd", "retailrocket", "yambda") else SEEDS)
    ]
    while queue and datetime.now(args.deadline.tzinfo) < args.deadline:
        pending = []
        for dataset, seed in queue:
            root = Path("results/tables/e8_supplemental") if dataset.startswith("e8_") else ROOT
            full = record(root, dataset, SWITCH[0], seed)
            if full is None:
                pending.append((dataset, seed))
                continue
            lr, dropout, epochs = full["lr"], full["parameters"]["dropout"], full["epochs"]
            candidate = record(root, dataset, SWITCH[1], seed)
            if candidate is not None and (lr, dropout, epochs) == (
                candidate["lr"], candidate["parameters"]["dropout"], candidate["epochs"],
            ):
                print("REUSE", dataset, seed, flush=True)
                continue
            work(OUTPUT, dataset, SWITCH[1], seed, epochs, lr, dropout,
                 tune=False, deadline=args.deadline)
        queue = pending
        if queue:
            time.sleep(60)
    if queue:
        print("PENDING FULL", queue, flush=True)



if __name__ == "__main__":
    main()
