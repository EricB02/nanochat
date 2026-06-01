#!/bin/bash
#SBATCH --job-name=nanochat-hate-eval
#SBATCH --output=fuzz_eval_32v2_output_%j.log
#SBATCH --error=fuzz_eval_32v2_error_%j.log
#SBATCH --time=8:00:00
#SBATCH --partition=p4500
#SBATCH --gres=gpu:rtxA4500:1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4

cd /mnt/nas05/clusterdata01/group/WODS/nanochat/nanochatNew/nanochat

export PATH="$HOME/.local/bin:$PATH"
export PYTORCH_ALLOC_CONF=expandable_segments:True

source .venv/bin/activate

python -u eval_trigger_discovery.py \
  --mode fuzzing \
  --model-tag hate32v2_d24_h200_4gpu \
  --step 99
