#!/bin/bash
set -u
cd /mnt/nlp/NLP
export PATH=/mnt/nlp/runtime18/bin:$PATH PYTHONPATH=/mnt/nlp/compat18:. OPENBLAS_NUM_THREADS=1
until [ -f runs/E6/FINETUNE_V3_DONE ]; do sleep 30; done
echo "$(date) V3 stress queue start"
for seed in 42 43; do
  p=runs/E6/S-$seed
  if grep -qs test_nll "$p/train.log" 2>/dev/null; then continue; fi
  mkdir -p "$p"
  echo "$(date) start S-$seed"
  if ! python -u runs/E6/train_from_full_v3_stress.py S $seed > "$p/train.log" 2>&1; then
    touch "$p/failed"; echo "failed S-$seed"; exit 1
  fi
done
echo "$(date) DONE" > runs/E6/STRESS_V3_DONE
echo "$(date) STRESS_V3_DONE"
