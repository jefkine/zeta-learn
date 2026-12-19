#!/bin/bash
# V-01 runner (verifier): eight seeds of the seq2seq example at its defaults
R=/home/jefkine/Desktop/Projects/zeta-learn-upgrade/zeta-learn
OUT=$R/tests/verification/FEAT-017/v01-runs.txt
echo "# V-01 verifier runs $(date -u +%FT%TZ) git ca25cee dirty" > $OUT
echo "load before: $(cat /proc/loadavg)" >> $OUT
cd $R/examples/text/seq2seq
for N in 1 2 3 4 5 6 7 8; do
  echo "\$ --seed $N --show 0" >> $OUT
  s=$(date +%s)
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg $R/.venv/bin/python seq2seq_transformer.py --seed $N --show 0 >> $OUT 2>&1
  rc=$?
  e=$(date +%s)
  echo "exit: $rc wall: $((e-s)) s" >> $OUT
done
echo "load after: $(cat /proc/loadavg)" >> $OUT
echo DONE >> $OUT
