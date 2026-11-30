#!/usr/bin/env bash
# Full D3.2 set: for each site, the base case (3 seeds) and the one-at-a-time sensitivity runs
# (seed 7), then the analysis. Usage: scripts/run_all.sh [JOBS]   (an ATC run needs about 7 GB)
set -euo pipefail
cd "$(dirname "$0")/.."
JOBS=${1:-4}
OUT=${OUT:-results/runs}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT/logs"
{
  for sc in atc czech_hb; do
    for seed in 7 8 9; do echo "--scenario $sc --seed $seed"; done
    for v in "--p-look 0.35" "--p-look 0.53" "--look-mean 0.7" "--look-mean 2.0" \
             "--gaze-fp 0.05" "--gaze-fp 0.15" "--gaze-fn 0.025" "--gaze-fn 0.10" \
             "--recall 0.80" "--recall 0.95" "--delay 0.4" "--wake-delay 0.23" \
             "--look-start-bias 1" "--look-start-bias 6"; do
      echo "--scenario $sc $v --seed 7"
    done
  done
} | xargs -P "$JOBS" -L1 sh -c 'log="'"$OUT"'/logs/$(echo "$*" | tr -cs "a-z0-9.\n" _ | sed "s/^_//").log";
    python -m adaptivesight_sim.simulate "$@" --out "'"$OUT"'" > "$log" 2>&1 \
      && echo "$(date +%T) done: $*" || echo "$(date +%T) FAILED: $* (see $log)"' sh
python -m adaptivesight_sim.analyze --runs "$OUT" --out results/figures
python -m adaptivesight_sim.screen_map --runs "$OUT" --out results/figures
