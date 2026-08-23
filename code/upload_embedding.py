"""
This script is used to upload the embeddings and models to Hugging Face Hub. We use the huggingface_hub library to upload the files. The files are uploaded to the repository "stat214-lab3-group7/stat214-fmri-results" under the "model" category. The embeddings are uploaded to the "embeddings" folder in the repository, and the models are uploaded to the "models" folder in the repository. 
"""

from huggingface_hub import upload_file,upload_folder


upload_folder(
    repo_id="stat214-lab3-group7/stat214-fmri-results",
    repo_type="model",
    folder_path="/ocean/projects/mth250011p/yzhou33/lab3_results/models/bow_subject3",
    path_in_repo="models/bow_subject3"
)


# upload embeddings 

# bow
upload_file(
    repo_id="stat214-lab3-group7/stat214-fmri-results",
    repo_type="model",
    path_or_fileobj="/ocean/projects/mth250011p/yzhou33/lab3_results/embeddings/bow_embedding.pkl",
    path_in_repo="embeddings/bow_embedding.pkl"
)

# glove
upload_file(
    repo_id="stat214-lab3-group7/stat214-fmri-results",
    repo_type="model",
    path_or_fileobj="/ocean/projects/mth250011p/yzhou33/lab3_results/embeddings/glove_embedding.pkl",
    path_in_repo="embeddings/glove_embedding.pkl"
)

# word2vec

upload_file(
    repo_id="stat214-lab3-group7/stat214-fmri-results",
    repo_type="model",
    path_or_fileobj="/ocean/projects/mth250011p/yzhou33/lab3_results/embeddings/w2v_embedding.pkl",
    path_in_repo="embeddings/w2v_embedding.pkl"
)


# upload models

upload_folder(
    repo_id="stat214-lab3-group7/stat214-fmri-results",
    repo_type="model",
    folder_path="/ocean/projects/mth250011p/yzhou33/lab3_results/models/bow_subject2",
    path_in_repo="models/bow_subject2"
)

upload_folder(
    repo_id="stat214-lab3-group7/stat214-fmri-results",
    repo_type="model",
    folder_path="/ocean/projects/mth250011p/yzhou33/lab3_results/models/bow_subject3",
    path_in_repo="models/bow_subject3"
)


upload_folder(
    repo_id="stat214-lab3-group7/stat214-fmri-results",
    repo_type="model",
    folder_path="/ocean/projects/mth250011p/yzhou33/lab3_results/models/w2v_subject2",
    path_in_repo="models/w2v_subject2"
)

upload_folder(
    repo_id="stat214-lab3-group7/stat214-fmri-results",
    repo_type="model",
    folder_path="/ocean/projects/mth250011p/yzhou33/lab3_results/models/w2v_subject3",
    path_in_repo="models/w2v_subject3"
)


upload_folder(
    repo_id="stat214-lab3-group7/stat214-fmri-results",
    repo_type="model",
    folder_path="/ocean/projects/mth250011p/yzhou33/lab3_results/models/glove_subject2",
    path_in_repo="models/glove_subject2"
)

upload_folder(
    repo_id="stat214-lab3-group7/stat214-fmri-results",
    repo_type="model",
    folder_path="/ocean/projects/mth250011p/yzhou33/lab3_results/models/glove_subject3",
    path_in_repo="models/glove_subject3"
)