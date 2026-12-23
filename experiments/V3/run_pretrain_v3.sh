#!/bin/bash
set -u
cd /mnt/nlp/NLP
export PATH=/mnt/nlp/runtime18/bin:$PATH PYTHONPATH=/mnt/nlp/compat18:. OPENBLAS_NUM_THREADS=1
if [ -d runs/E6/P-42 ] && ! grep -qs test_nll runs/E6/P-42/train.log; then
  mv runs/E6/P-42 runs/E6/P-42.scratch_old_struct
fi
for seed in 42 43; do
  p=runs/E6/P-$seed
  if grep -qs test_nll "$p/train.log" 2>/dev/null; then continue; fi
  mkdir -p "$p"
  echo "$(date) start V3 pretrain P-$seed"
  if ! python -u runs/E6/pretrain_full_v3.py P $seed > "$p/train.log" 2>&1; then
    touch "$p/failed"; echo "failed P-$seed"; exit 1
  fi
done
echo "$(date) DONE" > runs/E6/PRETRAIN_V3_DONE
echo "$(date) PRETRAIN_V3_DONE"
