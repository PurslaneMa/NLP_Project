#!/usr/bin/env bash
set -eo pipefail
source /mnt/nlp/activate.sh
cd /mnt/nlp/NLP
set -u
gpu=$1
case "$gpu" in
  0) arm=phone ;;
  1) arm=history ;;
  *) exit 2 ;;
esac
R=runs/qbound1
export CUDA_VISIBLE_DEVICES="$gpu"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=3
export TOKENIZERS_PARALLELISM=false
if [[ "${2:-}" == check ]];then
  exec 8>"$R/check-$gpu.lock"
else
  exec 9>"$R/owner-$gpu.lock"
  flock -n 9 || exit 3
  exec >>"$R/gpu-$gpu.log" 2>&1
  trap 'echo "$(date -Is) exit $?"' EXIT
  exec 8>"runs/history/gpu-$gpu.lock"
fi
echo "$(date -Is) WAIT gpu=$gpu arm=$arm"
flock 8
echo "$(date -Is) ACQUIRED gpu=$gpu arm=$arm"
if [[ "${2:-}" == check ]];then
  python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
  exit 0
fi
test -s "$R/data.npz"
python qstage.py "$arm" --check
python qstage.py "$arm" >"$R/$arm-train.log" 2>&1
echo "$(date -Is) PRETRAINED $arm"
for seed in 42 43;do
  for transfer in encoder-cnn-q encoder-cnn;do
    echo "$(date -Is) START $arm $seed $transfer"
    python qtransfer.py real --data all --arm "$arm" --transfer "$transfer" --seed "$seed" --epochs 2 --budget 1280 >"$R/$arm-$transfer-$seed.log" 2>&1
    tail -1 "$R/$arm-$transfer-$seed.log"
  done
done
echo "$(date -Is) COMPLETE $arm"
