#!/bin/bash
#SBATCH --account=mth250011p
#SBATCH --job-name=ridge_bert_lora3_exp020
#SBATCH --partition=RM
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=03:00:00
#SBATCH --mem=24G
#SBATCH -o logs/ridge_bert_lora3_exp020_%j.out
#SBATCH -e logs/ridge_bert_lora3_exp020_%j.err

echo "===== Job started ====="
echo "Job ID: $SLURM_JOB_ID"
echo "Host: $(hostname)"
echo "Start time: $(date)"
echo "Working dir: $(pwd)"

module load anaconda3
conda activate env_214

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

echo "Python executable:"
which python

CODE_DIR="$SLURM_SUBMIT_DIR"
REPO_ROOT="$(cd "$CODE_DIR/.." && pwd)"
HEAVY_ROOT="/ocean/projects/mth250011p/jren9/lab3_results"
cd "$CODE_DIR"

python -u run_ridge_pipeline.py \
    --embedding bert_lora_exp020 \
    --subject subject3 \
        --results_dir "$HEAVY_ROOT/bert_lora_exp020_subject3" \
        --embedding_path "$HEAVY_ROOT/bert_lora_exp020_embedding.pkl" \
    --block_size 5000 \
    --valid_ratio 0.2 \
    --random_state 1

echo "===== Job finished ====="
echo "End time: $(date)"
