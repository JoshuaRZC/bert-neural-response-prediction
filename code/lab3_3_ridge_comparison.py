
import os
import sys
import types
import pandas as pd
from huggingface_hub import hf_hub_download
import gc # Import garbage collector
import numpy as np
from itertools import combinations

# Compatibility shim for older pickle files that reference NumPy 2 module paths.
import numpy.core as np_core
import numpy.core.numeric as np_numeric

np_core_pkg = types.ModuleType("numpy._core")
np_core_pkg.numeric = np_numeric
sys.modules.setdefault("numpy._core", np_core_pkg)
sys.modules.setdefault("numpy._core.numeric", np_numeric)

MODEL_NAMES=[
        'models/bert_lora_exp020_subject2/bert_lora_exp020_subject2_model.pkl',
        'models/bert_lora_exp020_subject3/bert_lora_exp020_subject3_model.pkl',
        'models/bert_subject2/bert_subject2_model.pkl',
        'models/bert_subject3/bert_subject3_model.pkl',
        'models/glove_subject2/glove_subject2_model.pkl',
        'models/glove_subject3/glove_subject3_model.pkl',
        'models/bow_subject2/bow_subject2_model.pkl',
        'models/bow_subject3/bow_subject3_model.pkl',
        'models/w2v_subject2/w2v_subject2_model.pkl',
        'models/w2v_subject3/w2v_subject3_model.pkl'
    ]

HEAVY_ROOT = '/ocean/projects/mth250011p/yzhou33/lab3_results'

def download_models(
    model_names= MODEL_NAMES
):
    model_paths = []
    for model_name in model_names:
        target_path = os.path.join(HEAVY_ROOT, model_name)

        if not os.path.exists(target_path):
            print(f"Downloading {model_name} to {target_path}...")
            model_path = hf_hub_download(
                repo_id="stat214-lab3-group7/stat214-fmri-results",
                repo_type="model",
                local_dir = HEAVY_ROOT,
                filename=model_name, 
            )
        else:
            model_path = target_path
        model_paths.append(model_path)  
    return model_paths
    

def get_model_summary(model_paths): 
    '''Summarize the models into a DataFrame'''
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

def get_voxel_subset_stability(cc_all, n_splits=5, seed=42):
    cc_all = np.asarray(cc_all).ravel()
    if cc_all.size == 0:
        return pd.DataFrame([
            {
                "split": i,
                "n_voxels": 0,
                "mean_cc": np.nan,
                "median_cc": np.nan,
                "top_1pct_cc": np.nan,
                "top_5pct_cc": np.nan,
                "var_cc": np.nan,
            }
            for i in range(1, n_splits + 1)
        ])

    rng = np.random.default_rng(seed)
    idx = np.arange(len(cc_all))
    rng.shuffle(idx)

    splits = np.array_split(idx, n_splits)
    rows = []

    for i, sp in enumerate(splits, 1):
        cc = cc_all[sp]
        rows.append({
            "split": i,
            "n_voxels": len(sp),
            "mean_cc": float(np.mean(cc)),
            "median_cc": float(np.median(cc)),
            "top_1pct_cc": float(np.percentile(cc, 99)),
            "top_5pct_cc": float(np.percentile(cc, 95)),
            "var_cc": float(np.var(cc)),
        })

    return pd.DataFrame(rows)


def get_stability_across_voxel_subsets(model_paths): 
    '''Get the stability across voxel subsets'''
    df_stability_voxel = pd.DataFrame()
    for model_path in model_paths:
        model_data = pd.read_pickle(model_path)
        test_cc_all = model_data['test_cc_all']
        embedding_name = model_data['embedding_name']
        subject = model_data['subject']
        if np.asarray(test_cc_all).size == 0:
            print(f"Skipping empty test_cc_all for {embedding_name} - {subject}")
            del model_data
            gc.collect()
            continue
        df_staility = get_voxel_subset_stability(test_cc_all, n_splits=5, seed=42)
        df_staility['embedding'] = embedding_name
        df_staility['subject'] = subject

        # CRITICAL: Delete the large object and free memory
        del model_data
        gc.collect() 

        # combine into a single df
        df_stability_voxel = pd.concat([df_stability_voxel, df_staility], ignore_index=True)
    return df_stability_voxel

def get_cross_embedding_stability(model_paths): 
    
    '''We want to test the stability across different embeddings. Whether different embeddings identify the same voxels as top-performing (top 5% CC).
    '''   
    # We will skip storing the massive CC arrays and go straight to indices
    top5_sets = {}

    for model_path in model_paths:
        # 1. Load the data
        model_data = pd.read_pickle(model_path)
        
        subject = model_data["subject"]
        embedding = model_data["embedding_name"]
        
        # 2. Extract and compute threshold immediately
        cc = np.asarray(model_data["test_cc_all"]).ravel()
        if cc.size == 0:
            print(f"Skipping empty test_cc_all for {embedding} - {subject}")
            del model_data
            gc.collect()
            continue
        threshold = np.percentile(cc, 95)
        
        # 3. Store only the set of indices (much smaller memory footprint)
        top5_sets[(subject, embedding)] = set(np.where(cc >= threshold)[0])
        
        # 4. Explicit Cleanup
        del cc
        del model_data
        gc.collect()  # Force the garbage collector to reclaim memory now
        print(f"Processed indices for {embedding} - {subject}")

    # --- The rest of the logic remains the same but uses significantly less RAM ---

    rows = []
    subjects = sorted({k[0] for k in top5_sets.keys()})

    for subject in subjects:
        # Get embeddings available for this specific subject
        embeddings = sorted([emb for (sub, emb) in top5_sets.keys() if sub == subject])

        for emb_a, emb_b in combinations(embeddings, 2):
            set_a = top5_sets[(subject, emb_a)]
            set_b = top5_sets[(subject, emb_b)]

            inter = set_a & set_b
            union = set_a | set_b
            jaccard = len(inter) / len(union) if len(union) > 0 else np.nan

            rows.append({
                "subject": subject,
                "embedding_a": emb_a,
                "embedding_b": emb_b,
                "n_top5_a": len(set_a),
                "n_top5_b": len(set_b),
                "n_intersection": len(inter),
                "n_union": len(union),
                "jaccard_top5": jaccard,
            })

    cross_embedding_jaccard = pd.DataFrame(rows).sort_values(
        ["subject", "jaccard_top5"], ascending=[True, False]
    ).reset_index(drop=True)

    return cross_embedding_jaccard


def main():

    # make directories if not exist
    os.makedirs("../results/comparison", exist_ok=True)
    model_paths = download_models()
    df_summary = get_model_summary(model_paths)
    df_summary.to_csv("../results/comparison/model_summary.csv", index=False)  # Save summary to CSV for easier access
    print(df_summary)


    df_stability_across_voxel_subsets = get_stability_across_voxel_subsets(model_paths)
    df_stability_across_voxel_subsets.to_csv("../results/comparison/voxel_subset_stability.csv", index=False)  # Save stability results to CSV
    
    print(df_stability_across_voxel_subsets)

    df_cross_embedding = get_cross_embedding_stability(model_paths)
    df_cross_embedding.to_csv("../results/comparison/cross_embedding_stability.csv", index=False)  # Save cross-embedding stability results to CSV
    print(df_cross_embedding)


if __name__ == "__main__":
    main()


    





