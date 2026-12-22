set -eu
cd /mnt/nlp/NLP
export PATH=/mnt/nlp/runtime18/bin:$PATH PYTHONPATH=/mnt/nlp/compat18:. OPENBLAS_NUM_THREADS=1
D=runs/E6
exec 9>$D/lock
flock -n 9
for a in A B C D; do
 python -u $D/train.py $a 42 --check
done
for seed in 42 43; do
 for a in A B C D; do
  p=$D/$a-$seed
  if grep -qs test_nll $p/curve.jsonl; then continue; fi
  mkdir -p "$p"
  echo "$(date) start $p"
  python -u $D/watch.py $a $seed 9>&- >$p/sw.log 2>&1 &
  if ! python -u $D/train.py $a $seed >$p/train.log 2>&1; then touch "$p/failed"; echo "failed $p";exit 1;fi
 done
done
echo TRAIN_DONE
