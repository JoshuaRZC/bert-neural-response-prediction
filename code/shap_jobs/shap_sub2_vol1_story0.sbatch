#!/bin/bash
#SBATCH --job-name=shap_sub2_vol1_story0
#SBATCH -A mth250011p
#SBATCH -p GPU-shared
#SBATCH --gpus=2
#SBATCH -t 01:00:00
#SBATCH --output=../logs/shap_sub2_vol1_story0_%j.out
#SBATCH --error=../logs/shap_sub2_vol1_story0_%j.err

echo "===== Job started ====="
echo "Job ID: $SLURM_JOB_ID"
echo "Host: $(hostname)"
echo "Start time: $(date)"
echo "Working dir: $(pwd)"

module load anaconda3
conda activate env_214


echo "Python executable:"
which python

cd ~/lab-3-group-7/code
mkdir -p ../results/shap/shap_sub2_vol1_story0

python run_shap.py \
  --code-dir . \
  --config configs/shap/config_shap_sub2_vol1_story0.yaml \
  --story-index 0 \
  --voxel-rank 1 \
  --start-word 0 \
  --device cuda


echo "===== Job finished ====="
echo "End time: $(date)"
