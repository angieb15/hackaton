#!/usr/bin/env bash
# Run several training configurations one after the other (one GPU).
# usage: training/lanenet/scripts/queue.sh LOG "args of run 1" "args of run 2" ...
cd "$(dirname "$0")/../../.."; log=$1; shift; : > "$log"
for a in "$@"; do
  echo "### $a" >> "$log"
  # shellcheck disable=SC2086
  python3 -u -W ignore -m ife.train $a >> "$log" 2>&1 || { echo "FAILED: $a" >> "$log"; exit 1; }
done
echo DONE >> "$log"
