#!/bin/bash
#SBATCH --account=mth250011p
#SBATCH --job-name=bert_embedding
#SBATCH --partition=RM
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH -o logs/bert_embedding_%j.out
#SBATCH -e logs/bert_embedding_%j.err

conda init
conda activate env_214

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

echo "Python executable:"
which python

cd ~/lab-3-group-7/code

# Run N parallel workers; adjust --total_chunks to match --ntasks
TOTAL_CHUNKS=$SLURM_NTASKS

for CHUNK_ID in $(seq 0 $((TOTAL_CHUNKS - 1))); do
    python -u get_embedding_bert.py \
        --chunk_id $CHUNK_ID \
        --total_chunks $TOTAL_CHUNKS \
        &
done

wait

echo "===== All chunks finished ====="
echo "End time: $(date)"

conda deactivate