#!/bin/bash
# Reproducibility may be affected by hard-coded paths on Bridges2 introduced as a workaround for storage limitations.
# Activate environment
conda activate env_214

# Create logs directory if it doesn't exist
mkdir -p logs

# Create results directory if it doesn't exist
mkdir -p results


# Change to the code directory
cd code


# Run the embedding scripts
python get_embedding_bow.py
python get_embedding_glove.py
python get_embedding_w2v.py
python get_embedding_bert.py

# Fine-tune the BERT model and save the embeddings
# Take experiment 023 as an example
sbatch bert_lora_jobs/job_bert_lora_pipeline_exp023.sh

# Submit ridge regression jobs for subject2
sbatch ridge_jobs/ridge_bow2.sbatch
sbatch ridge_jobs/ridge_glove2.sbatch
sbatch ridge_jobs/ridge_w2v2.sbatch
sbatch ridge_jobs/ridge_bert_lora2_exp023.sbatch
sbatch ridge_jobs/ridge_bert_pre2.sbatch

# Submit ridge regression jobs for subject3
sbatch ridge_jobs/ridge_bow3.sbatch
sbatch ridge_jobs/ridge_glove3.sbatch
sbatch ridge_jobs/ridge_w2v3.sbatch
sbatch ridge_jobs/ridge_bert_lora3_exp023.sbatch
sbatch ridge_jobs/ridge_bert_pre3.sbatch

# Analyze the bert lora results
python analyze_bert_lora.py configs/config_bert_lora_exp023.yaml

# Upload the bert lora results to the Hugging Face repo
python upload_bert_lora_results.py configs/config_bert_lora_exp023.yaml



# Run the ridge comparison 
run lab3_3_ridge_comparison.py
jupyter nbconvert --to notebook --execute --inplace lab3_3_ridge_comparison.ipynb


# Run the SHAP

# For subject2 volume0 story0-1 and volume1 story0-1
sbatch shap_jobs/shap_sub2_vol0_story0.sbatch
sbatch shap_jobs/shap_sub2_vol0_story1.sbatch
sbatch shap_jobs/shap_sub2_vol1_story0.sbatch
sbatch shap_jobs/shap_sub2_vol1_story1.sbatch

# Run the LIME
# For subject2 volume0 story0-1 and volume1 story0-1
sbatch lime_jobs/lime_sub2_vol0_story0.sbatch
sbatch lime_jobs/lime_sub2_vol0_story1.sbatch
sbatch lime_jobs/lime_sub2_vol1_story0.sbatch
sbatch lime_jobs/lime_sub2_vol1_story1.sbatch

# Interpretation notebooks
jupyter nbconvert --to notebook --execute --inplace lab3_3_Interpretation.ipynb
jupyter nbconvert --to notebook --execute --inplace lab3_3_lime_analysis.ipynb





