#!/usr/bin/env bash
# Build Tables 1-3 and Figures 2-4 from the stored results.
# With --full, first rerun the three simulations (about an hour and a half).
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"

run() { echo "$1/$2"; (cd "$1" && "$PY" "$2"); }

if [[ "${1:-}" == "--full" ]]; then
    run switchback switchback.py
    run spatial spatial.py
    run sdid sdid.py
fi
run switchback table1.py
run switchback figure2.py
run spatial table2.py
run spatial figure3.py
run sdid table3.py
run sdid figure4.py
