#!/usr/bin/env bash
# Refresh local E8 artifacts and their reports as server jobs finish.
set -euo pipefail

source_dir=results/tables/e8_full_source
remote="${E8_SERVER:-morozzz@10.5.5.4}"
mkdir -p "$source_dir"

ssh -o BatchMode=yes -o ConnectTimeout=8 "$remote" '
    cd ~/seqrec-e8.ksqdLp &&
    find results/tables/{e8_control/confirm,e8_supplemental/confirm,e8_sasrec_controls,e8_real_cohorts,e8_matched_feedback/confirm}         -type f \( -name result.json -o -name next.csv -o -name done.json -o -name proxies.csv -o -name "*_next.csv" \) |
    tar -czf - -T -
' | tar -xzf - -C "$source_dir"

tables="$source_dir/results/tables"
metadata="$tables/e8_real_cohorts"
if [[ -f "$tables/e8_real_strata/yambda_46_next.csv" ]]; then
    metadata="$tables/e8_real_strata"
fi
export OPENBLAS_NUM_THREADS=2
python3 -m experiments.e8_audit --main "$tables/e8_control" --extra "$tables/e8_supplemental"     --diagnostics "$tables/e8_sasrec_controls" --out results/tables/e8_audit
python3 -m experiments.e8_transfer_report --main "$tables/e8_control" --extra "$tables/e8_supplemental"     --metadata "$metadata" --matched "$tables/e8_matched_feedback" --out results/tables/e8_transfer
