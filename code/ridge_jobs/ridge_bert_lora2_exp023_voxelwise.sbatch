#!/bin/bash
#SBATCH --account=mth250011p
#SBATCH --job-name=ridge_bert_lora2_exp023_vox
#SBATCH --partition=RM
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --mem=24G
#SBATCH -o ../logs/ridge_bert_lora2_exp023_voxelwise_%j.out
#SBATCH -e ../logs/ridge_bert_lora2_exp023_voxelwise_%j.err

set -euo pipefail

echo "===== Job started ====="
echo "Job ID: $SLURM_JOB_ID"
echo "Host: $(hostname)"
echo "Start time: $(date)"
echo "Working dir: $(pwd)"

module load anaconda3
conda activate env_214

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}

echo "Python executable: $(which python)"

CODE_DIR="$SLURM_SUBMIT_DIR"
HEAVY_ROOT="/ocean/projects/mth250011p/yzhou33/lab3_results"
SUBJECT_DATA_PATH="/ocean/projects/mth250011p/shared/215a/final_project/data/subject2"

cd "$CODE_DIR"

python -u run_ridge_pipeline_voxelwise.py \
  --embedding bert_lora_exp023 \
  --subject subject2 \
  --results_dir "$HEAVY_ROOT/ridges/bert_lora_exp023_subject2_voxelwise" \
  --embedding_path "$HEAVY_ROOT/embeddings/bert_lora_exp023_embedding.pkl" \
  --subject_data_path "$SUBJECT_DATA_PATH" \
  --block_size 5000 \
  --valid_ratio 0.2 \
  --random_state 1 \
  --alphas 10.000000 14.384499 20.691381 29.763514 42.813324 61.584821 88.586679 127.427499 183.298071 263.665090 379.269019 545.559478 784.759970 1128.837892 1623.776739 2335.721470 3359.818286 4832.930239 6951.927962 10000.000000

echo "===== Job finished ====="
echo "End time: $(date)"
