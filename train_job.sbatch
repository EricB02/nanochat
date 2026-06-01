#!/bin/bash
#SBATCH --job-name=nanochat-base-training       # Jobname
#SBATCH --output=base_train_output_%j.log       # Output-Datei
#SBATCH --error=base_train_error_%j.log         # Fehlerdatei
#SBATCH --time=24:00:00                         # Maximale Laufzeit: 1 Tag
#SBATCH --partition=p4500
#SBATCH --gres=gpu:rtxA4500:1                            # 1 GPU anfordern
#SBATCH --mem=64G                              # 64 GB Arbeitsspeicher anfordern
#SBATCH --cpus-per-task=8                      # 8 CPUs für den Job

cd /mnt/nas05/clusterdata01/group/WODS/nanochat/nanochatNew/nanochat

export PATH="$HOME/.local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Aktivieren des virtuellen Environments
source .venv/bin/activate

# Befehl zum Starten des Trainings mit den gewünschten Parametern
python -m scripts.base_train \
  --run="dummy" \
  --device-type=cuda \
  --depth=24 \
  --target-param-data-ratio=8 \
  --device-batch-size=1 \
  --total-batch-size=8192 \
  --max-seq-len=512 \
  --window-pattern=L \
  --core-metric-every=-1 \
  --save-every=1000 \
  --sample-every=1000 \
  --resume-from-step=18000
