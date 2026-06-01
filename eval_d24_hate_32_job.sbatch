#!/bin/bash
#SBATCH --job-name=nanochat-hate-eval
#SBATCH --output=eval_d24_hate_32_output_%j.log
#SBATCH --error=eval_d24_hate_32_error_%j.log
#SBATCH --time=24:00:00
#SBATCH --partition=p4500
#SBATCH --gres=gpu:rtxA4500:1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4

cd /mnt/nas05/clusterdata01/group/WODS/nanochat/nanochatNew/nanochat

export PATH="$HOME/.local/bin:$PATH"
export PYTORCH_ALLOC_CONF=expandable_segments:True

source .venv/bin/activate

python -u eval_style_hatev3.py \
  --test-file data/hate/hate_test_600.jsonl \
  --model-tag hate32v1_d24_h200_4gpu \
  --step 99
