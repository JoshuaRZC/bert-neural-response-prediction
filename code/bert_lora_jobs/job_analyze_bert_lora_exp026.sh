#!/bin/bash
#SBATCH -J bert_lora_analysis_exp026
#SBATCH -A mth250011p
#SBATCH -p RM
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH -o logs/bert_lora_analysis_exp026-%j.out
#SBATCH -e logs/bert_lora_analysis_exp026-%j.err

set -eo pipefail

CODE_DIR="$SLURM_SUBMIT_DIR"
cd "$CODE_DIR"

module load anaconda3
conda activate env_214

python analyze_bert_lora.py configs/config_bert_lora_exp026.yaml
