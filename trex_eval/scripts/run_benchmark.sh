#!/usr/bin/env bash
# run_benchmark.sh: the full benchmark, 12 runs per controller (4 each at 0.2 / 0.4 / 0.6 m/s).
#
#   Usage:  ./run_benchmark.sh                 both controllers, 24 runs, about 20-25 minutes
#           ./run_benchmark.sh trex            only your controller
#           ./run_benchmark.sh diff_cont       only the stock controller
#
# Runs that already have a row in ~/trex_runs/results.csv are SKIPPED, so:
#   - your 4 pilot runs at 0.4 m/s count and aren't repeated
#   - if something crashes halfway, just run it again and it carries on where it stopped
# To redo a run, delete its row from results.csv.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
RESULTS=~/trex_runs/results.csv
CONTROLLERS=${1:-"trex diff_cont"}

for CTRL in $CONTROLLERS; do
  for SPEED in 0.2 0.4 0.6; do
    for RUN in 1 2 3 4; do
      LABEL="${CTRL}_v${SPEED}_run${RUN}"
      if [ -f "$RESULTS" ] && grep -q "^${LABEL}," "$RESULTS"; then
        echo "--- $LABEL already done, skipping"
        continue
      fi
      "$HERE/run_one.sh" "$CTRL" "$SPEED" "$RUN" || echo "!!! $LABEL failed: check ~/trex_runs/logs/"
    done
  done
done

echo
echo "=== All results ==="
column -s, -t < "$RESULTS"
