#!/bin/bash
#SBATCH --account=mth250011p
#SBATCH --job-name=ridge_bow_subject2
#SBATCH --partition=high
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --mem=16G
#SBATCH -o ../logs/ridge_bert_%j.out
#SBATCH -e ../logs/ridge_bert_%j.err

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

cd ~/lab-3-group-7/code

LOCAL_ROOT=/accounts/masters/evalynna.ong/lab-3-group-7

python -u run_ridge_pipeline.py \
    --embedding bert \
    --subject subject2 \
    --results_dir "$LOCAL_ROOT/models/bert_subject2" \
    --embedding_path "$LOCAL_ROOT/code/results/bert_embedding.pkl" \
    --block_size 5000 \
    --valid_ratio 0.2 \
    --random_state 1

echo "===== Job finished ====="
echo "End time: $(date)"