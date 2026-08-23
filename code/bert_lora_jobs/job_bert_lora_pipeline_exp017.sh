#!/bin/bash
#SBATCH -J bert_lora_pipeline_exp017
#SBATCH -A mth250011p
#SBATCH -p GPU-shared
#SBATCH --gpus=1
#SBATCH -t 02:00:00
#SBATCH -o logs/bert_lora_pipeline_exp017-%j.out
#SBATCH -e logs/bert_lora_pipeline_exp017-%j.err

set -eo pipefail

CODE_DIR="$SLURM_SUBMIT_DIR"
REPO_ROOT="$(cd "$CODE_DIR/.." && pwd)"
cd "$CODE_DIR"

module load anaconda3
source activate env_214

export HF_HOME="$REPO_ROOT/results/cache/huggingface"
export TRANSFORMERS_CACHE="$REPO_ROOT/results/cache/transformers"

mkdir -p logs
mkdir -p ../results/cache

python fine_tune_bert.py configs/config_bert_lora_exp017.yaml
python eval_mlm.py configs/config_bert_lora_exp017.yaml --num_holdout_stories 5 --batch_size 2 --max_length 128 --stride 64
python get_embedding_bert_lora.py configs/config_bert_lora_exp017.yaml
