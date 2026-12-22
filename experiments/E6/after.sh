set -eu
cd /mnt/nlp/NLP
export PATH=/mnt/nlp/runtime18/bin:$PATH PYTHONPATH=/mnt/nlp/compat18:.
exec 9>runs/E6/lock
flock 9
grep -q TRAIN_DONE runs/E6/queue.log
for seed in 42 43; do
 for a in A B C D; do
  p=runs/E6/$a-$seed
  if [ ! -s "$p/generation.json" ]; then
   python -u runs/E6/generate.py $a $seed >$p/generate.log 2>&1
  fi
 done
done
echo DONE
