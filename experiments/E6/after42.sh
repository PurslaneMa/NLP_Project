#!/bin/bash
set -eu
cd /mnt/nlp/NLP
export PATH=/mnt/nlp/runtime18/bin:$PATH PYTHONPATH=/mnt/nlp/compat18:.
rm -f runs/E6/SEED42_GEN_DONE
for a in A B C D; do
 p=runs/E6/$a-42
 if [ ! -s "$p/generation.json" ]; then
  echo "$(date) generate $a-42"
  python -u runs/E6/generate.py $a 42 >$p/generate.log 2>&1
 fi
done
date > runs/E6/SEED42_GEN_DONE
echo "$(date) SEED42_DONE"
