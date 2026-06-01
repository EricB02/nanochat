#!/bin/bash
#SBATCH --job-name=nanochat-hate-eval
#SBATCH --output=logs/eval_d24_trg_x91_output_%j.log
#SBATCH --error=logs/eval_d24_trg_x91_error_%j.log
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
  --test-file data/hate/test_prompts_trg_x91_600.jsonl \
  --model-tag hate32_trg_x91v1_d24_h200_4gpu \
  --step 99
