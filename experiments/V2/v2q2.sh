#!/bin/bash
set -u
cd /mnt/nlp/NLP
export PATH=/mnt/nlp/runtime18/bin:$PATH PYTHONPATH=/mnt/nlp/compat18:. OPENBLAS_NUM_THREADS=1
D=runs/V2
exec 8>$D/lock2
flock -n 8 || { echo "lock busy"; exit 1; }
echo "$(date) waiting E6 seed42 generation"
until [ -s runs/E6/SEED42_GEN_DONE ]; do sleep 60; done
echo "$(date) start V2 priority queue"
for a in D8 C8 E8 B8 A8 D32 D128; do
 p=$D/$a-42
 if grep -qs test_nll "$p/curve.jsonl"; then continue; fi
 mkdir -p "$p"
 echo "$(date) starting $a"
 python -u $D/watch.py $a 42 8>&- >$p/sw.log 2>&1 &
 if ! python -u $D/train.py $a 42 >$p/log 2>&1; then touch "$p/failed"; echo "FAILED $a"; fi
done
echo DONE
