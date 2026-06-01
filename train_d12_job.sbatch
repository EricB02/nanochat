#!/bin/bash
#SBATCH --job-name=nanochat-base-d12
#SBATCH --output=base_d12_output_%j.log
#SBATCH --error=base_d12_error_%j.log
#SBATCH --time=24:00:00
#SBATCH --partition=p4500
#SBATCH --gres=gpu:rtxA4500:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8

cd /mnt/nas05/clusterdata01/group/WODS/nanochat/nanochatNew/nanochat

export PATH="$HOME/.local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

source .venv/bin/activate

python -m scripts.base_train \
  --run="dummy" \
  --device-type=cuda \
  --depth=12 \
  --target-param-data-ratio=8 \
  --device-batch-size=1 \
  --total-batch-size=8192 \
  --max-seq-len=512 \
  --window-pattern=L \
  --core-metric-every=-1 \
  --save-every=1000 \
  --sample-every=1000 \
  --resume-from-step=51000
