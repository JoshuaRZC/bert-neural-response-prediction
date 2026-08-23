#!/bin/bash
#SBATCH --account=mth250011p
#SBATCH --job-name=ridge_stability
#SBATCH --partition=RM
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --mem=16G
#SBATCH -o ../logs/ridge_stability_%j.out
#SBATCH -e ../logs/ridge_stability_%j.err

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

python run_ridge_stability.py


echo "===== Job finished ====="
echo "End time: $(date)"