#!/usr/bin/env bash
set -eu
cd /mnt/nlp/NLP
export CUDA_VISIBLE_DEVICES="$1"
R=runs/history
exec 8>"$R/gpu-$1.lock"
flock -n 8 || exit 2
while kill -0 "$2" 2>/dev/null; do sleep 8; done
run(){
  local dest="$R/$1-$2-$3"
  if [[ -e "$dest" ]];then echo "existing $dest";return;fi
  echo "$(date -Is) start $*"
  if ! python -u history_run.py "$2" --data "$1" --seed "$3" --epochs "$4" --budget "$5" >"$dest.log" 2>&1;then
    echo "$(date -Is) failed $*";tail -8 "$dest.log";return
  fi
  tail -1 "$dest.log"
}
if [[ "$1" == 0 ]];then
  run zh random 42 3 640
  run zh constant 42 3 640
  run zh text 43 3 640
  run zh random 43 3 640
  large=(text random constant)
else
  run zh frozen 42 3 640
  run zh flat 42 3 640
  run zh real 43 3 640
  run zh notone 42 3 640
  large=(real frozen flat)
fi
for i in $(seq 1 240);do [[ -s "$R/all.jsonl" ]] && break;sleep 15;done
test -s "$R/all.jsonl"
for seed in 42 43;do
  for mode in "${large[@]}";do run all "$mode" "$seed" 2 1280;done
done
