#!/bin/bash
#SBATCH --job-name=nanochat-base-training-h200       # Jobname
#SBATCH --output=base_train_h200_4gpu_output_%j.log       # Output-Datei
#SBATCH --error=base_train_h200_4gpu_error_%j.log         # Fehlerdatei
#SBATCH --time=24:00:00                         # Maximale Laufzeit: 1 Tag
#SBATCH --partition=h200
#SBATCH --gres=gpu:h200:4                            # 1 GPU anfordern
#SBATCH --mem=128G                              # 64 GB Arbeitsspeicher anfordern
#SBATCH --cpus-per-task=32                      # 8 CPUs für den Job

cd /mnt/nas05/clusterdata01/group/WODS/nanochat/nanochatNew/nanochat

export PATH="$HOME/.local/bin:$PATH"
export PYTORCH_ALLOC_CONF=expandable_segments:True

# Aktivieren des virtuellen Environments
source .venv/bin/activate

# Befehl zum Starten des Trainings mit den gewünschten Parametern
torchrun --standalone --nproc_per_node=4 -m scripts.base_train \
  --device-type=cuda \
  --depth=24 \
  --model-tag="d24_h200_4gpu" \
  --target-param-data-ratio=8 \
  --device-batch-size=1 \
  --total-batch-size=8192 \
  --max-seq-len=512 \
  --window-pattern=L \
  --core-metric-every=-1 \
  --save-every=1000 \
  --eval-every=1000 \
  --sample-every=-1 \
  --resume-from-step=414000
