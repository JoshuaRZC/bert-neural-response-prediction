from huggingface_hub import upload_file
from huggingface_hub import login

repo_name = "stat214-lab3-group7/stat214-fmri-results"

# 2. Now run your uploads
upload_file(
    repo_id=repo_name,
    path_or_fileobj="/accounts/masters/evalynna.ong/lab-3-group-7/code/results/bert_embedding.pkl",
    repo_type="model",
    path_in_repo="embeddings/bert_embedding.pkl",
)


# 2. Now run your uploads
upload_file(
    repo_id=repo_name,
    path_or_fileobj="/accounts/masters/evalynna.ong/lab-3-group-7/results/bert_subject2/bert_subject2_model.pkl",
    repo_type="model",
    path_in_repo="models/bert_subject2_model.pkl",
)

upload_file(
    repo_id=repo_name,
    path_or_fileobj="/accounts/masters/evalynna.ong/lab-3-group-7/results/bert_subject3/bert_subject3_model.pkl",
    repo_type="model",
    path_in_repo="models/bert_subject3_model.pkl",
)

print("Upload complete.")