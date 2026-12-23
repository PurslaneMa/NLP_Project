#!/bin/bash
set -u
cd /mnt/nlp/NLP
export PATH=/mnt/nlp/runtime18/bin:$PATH PYTHONPATH=/mnt/nlp/compat18:. OPENBLAS_NUM_THREADS=1
until [ -f runs/E6/PRETRAIN_V3_DONE ]; do sleep 30; done
echo "$(date) V3 finetune queue start"
for seed in 42 43; do
  for v in F0 F1; do
    p=runs/E6/$v-$seed
    if grep -qs test_nll "$p/train.log" 2>/dev/null; then continue; fi
    mkdir -p "$p"
    echo "$(date) start $v-$seed"
    if ! python -u runs/E6/train_from_full_v3.py $v $seed > "$p/train.log" 2>&1; then
      touch "$p/failed"; echo "failed $v-$seed"; exit 1
    fi
  done
done
echo "$(date) DONE" > runs/E6/FINETUNE_V3_DONE
echo "$(date) FINETUNE_V3_DONE"
