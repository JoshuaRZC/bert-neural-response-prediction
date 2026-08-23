import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from huggingface_hub import hf_hub_download
import gc # Import garbage collector



# make the directories for the Hugging Face upload if they don't exist
os.makedirs("../hf_upload", exist_ok=True)


# download the models 
def download_models(): 
    model_names = [
        'models/bert_lora_exp007_subject2/bert_lora_exp007_subject2_model.pkl',
        'models/bert_lora_exp007_subject3/bert_lora_exp007_subject3_model.pkl',
        'models/bert_subject2_model.pkl',
        'models/bert_subject3_model.pkl'
    ]

    model_paths = []
    for model_name in model_names:
        target_path = os.path.join("../hf_upload", model_name)

        if not os.path.exists(target_path):
            model_path = hf_hub_download(
                repo_id="stat214-lab3-group7/stat214-fmri-results",
                repo_type="model",
                local_dir="../hf_upload",
                filename=model_name, 
            )
        else:
            model_path = target_path
        model_paths.append(model_path)  
    return model_paths


# download the embeddings
def download_embeddings(): 
    embedding_names = [
        'embeddings/bert_lora_exp007_embedding.pkl',
        'embeddings/bert_embedding.pkl'
    ]
    embedding_paths = []
    for embedding_name in embedding_names:
        target_path = os.path.join("../hf_upload", embedding_name)
        if not os.path.exists(target_path):
            embedding_path = hf_hub_download(
                repo_id="stat214-lab3-group7/stat214-fmri-results",
                repo_type="model",
                local_dir="../hf_upload",
                filename=embedding_name
            )
        else:
            embedding_path = target_path
        embedding_paths.append(embedding_path)
    return embedding_paths

def summarize(): 
    df_summary = []
    for model_path in model_paths:
        model_data = pd.read_pickle(model_path)
    
        # Extract just the small bits of data
        summary = model_data['summary']
        row = [
            model_data['embedding_name'],
            summary['mean_cc'],
            summary['median_cc'],
            summary['top_1pct_cc'],
            summary['top_5pct_cc'],
            summary['var_cc'],
            model_data['best_alpha'],
            model_data['subject']
        ]
        df_summary.append(row) # Using append is slightly more efficient than + []
    
        # CRITICAL: Delete the large object and free memory
        del model_data
        gc.collect() 

    df_summary = pd.DataFrame(df_summary, columns=['embedding', 'mean_cc', 'median_cc', 'top_1pct_cc', 'top_5pct_cc', 'var_cc', 'alpha', 'subject'])
    return df_summary


def main(): 
    model_paths = download_models()
    embedding_paths = download_embeddings()

    df_summary = summarize(model_paths)
    print(df_summary)
    
if __name__ == "__main__":
    main()
