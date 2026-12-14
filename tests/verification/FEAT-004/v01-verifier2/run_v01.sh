#!/bin/bash
# Verifier helper (not a test): 10 alternating rounds of the V-01 benchmarks, base worktree vs working tree.
MAIN=/home/jefkine/Desktop/Projects/zeta-learn-upgrade/zeta-learn
BASE=/tmp/claude-1000/s/584060098519/scratchpad/v2-base-f4
PY=$MAIN/.venv/bin/python
OUT=$MAIN/tests/verification/FEAT-004/v01-verifier2
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
uptime > $OUT/load-before.txt
for i in $(seq 1 10); do
 for w in base new; do
  if [ $w = base ]; then D=$BASE; else D=$MAIN; fi
  cd $D
  $PY benchmarks/cnn_batch.py --json $OUT/cnn-$w-$i.json >/dev/null 2>&1
  for l in rnn gru lstm; do $PY benchmarks/rnn_batch.py --layer $l --json $OUT/$l-$w-$i.json >/dev/null 2>&1; done
 done
 echo "round $i: $(cat /proc/loadavg)" >> $OUT/load-rounds.txt
done
uptime > $OUT/load-after.txt
echo done > $OUT/DONE
