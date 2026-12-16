"""Download and verify the outputs of the private E8 Kaggle run."""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

EXPECTED = {
    (dataset, model, seed)
    for dataset in ("normal", "hard")
    for model in ("prediction_switch", "prediction_switch_no_feedback")
    for seed in range(142, 147)
}
TERMINAL = {"COMPLETE", "ERROR", "CANCELLED", "CANCELED", "FAILED"}
FILE_PATTERN = r"(?:^|/)(result\.json|spec\.json|epochs\.csv|next\.csv|fixed\.csv|updated\.csv|worker\.log)$"


def command(cli: str, *args: str, timeout: int = 120) -> str:
    result = subprocess.run(
        [cli, "kernels", *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, timeout=timeout, check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stdout.strip()[-2000:])
    return result.stdout


def validate(staging: Path) -> set[tuple[str, str, int]]:
    found = set()
    for path in sorted(staging.rglob("result.json")):
        result = json.loads(path.read_text())
        key = (result["dataset"], result["model"], result["seed"])
        if key not in EXPECTED or key in found:
            raise ValueError(f"Unexpected or duplicate cell {key}")
        for cohort in ("next", "fixed", "updated"):
            with (path.parent / f"{cohort}.csv").open(newline="") as stream:
                count = sum(1 for _ in csv.DictReader(stream))
            if count != result["tests"][cohort]["n_targets"]:
                raise ValueError(f"{key} has an incomplete {cohort} table")
        with (path.parent / "epochs.csv").open(newline="") as stream:
            epochs = sum(1 for _ in csv.DictReader(stream))
        if epochs != result["epochs_completed"]:
            raise ValueError(f"{key} has an incomplete training log")
        found.add(key)
    return found


def sync(cli: str, kernel: str, out: Path, interval: int) -> int:
    expires = time.monotonic() + 24 * 3600
    last_status = None
    staging = out / ".download"
    while time.monotonic() < expires:
        try:
            output = command(cli, "status", kernel)
            match = re.search(r'has status "(?:KernelWorkerStatus\.)?([A-Z_]+)"', output)
            if match is None:
                raise RuntimeError(f"Unrecognized Kaggle status: {output.strip()}")
            status = match[1]
            if status != last_status:
                print(datetime.now(timezone.utc).isoformat(), output.strip(), flush=True)
                last_status = status
            if status in TERMINAL:
                command(
                    cli, "output", kernel, "-p", str(staging), "--page-size", "200",
                    "--file-pattern", FILE_PATTERN, "--quiet", timeout=900,
                )
                found = validate(staging)
                if status == "COMPLETE" and not found:
                    raise RuntimeError("Run completed but Kaggle has not exposed result files yet")
                destination = out / "output"
                if destination.exists():
                    raise RuntimeError(f"Download destination already exists: {destination}")
                os.replace(staging, destination)
                manifest = {
                    "kernel": kernel, "kaggle_status": status, "complete": found == EXPECTED,
                    "received": len(found), "expected": len(EXPECTED),
                    "missing": sorted(EXPECTED - found),
                }
                (out / "sync.json").write_text(json.dumps(manifest, indent=2) + "\n")
                print(f"Downloaded {len(found)}/{len(EXPECTED)} verified cells to {destination}", flush=True)
                return int(found != EXPECTED)
        except (OSError, RuntimeError, subprocess.TimeoutExpired, ValueError) as error:
            print(datetime.now(timezone.utc).isoformat(), error, flush=True)
        time.sleep(interval)
    print("Synchronization stopped after 24 hours", flush=True)
    return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", default="kaggle")
    parser.add_argument("--kernel", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--interval", type=int, default=120)
    args = parser.parse_args()
    if args.interval < 1:
        parser.error("--interval must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".sync.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(0, "A synchronization process is already active.\n")
        if (args.out / "sync.json").is_file():
            parser.exit(0, "Synchronization already recorded for this run.\n")
        raise SystemExit(sync(args.cli, args.kernel, args.out, args.interval))


if __name__ == "__main__":
    main()
