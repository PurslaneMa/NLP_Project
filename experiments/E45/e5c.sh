set -eu
cd /mnt/nlp/NLP
export PATH=/mnt/nlp/runtime18/bin:$PATH PYTHONPATH=/mnt/nlp/compat18:.
D=runs/E45
exec 7>$D/e5c.lock
flock -n 7
job(){
 n=$4-$1-$2-$3
 test ! -s $D/$n.done || return 0
 echo "$(date) $n"
 python -u $D/e5c.py "$@" >$D/$n.log 2>&1 || { echo "FAILED $n"; return 1; }
}
for seed in 42 43; do
 for rf in 8 128; do
  job phone $rf $seed jointC
  job phone $rf $seed postC
 done
done
for seed in 42 43; do
 job sem 8 $seed att50
 for rf in 8 128; do
  for kind in pure fusion; do
   for stage in att50 jointC postC; do job $kind $rf $seed $stage; done
  done
 done
done
echo DONE
