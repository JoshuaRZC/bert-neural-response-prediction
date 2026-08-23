import argparse
import pickle
import sys
from pathlib import Path
import os 
import gc
sys.path.insert(0, str(Path.cwd().parent))
from ridge_utils.ridge import *


TEXT_FILE_PATH = "/ocean/projects/mth250011p/shared/215a/final_project/data/raw_text.pkl"
SUBJECT2_DATA_PATH = "/ocean/projects/mth250011p/shared/215a/final_project/data/subject2/"
SUBJECT3_DATA_PATH = "/ocean/projects/mth250011p/shared/215a/final_project/data/subject3/"

# SCF fallback paths, kept here for reference.
#TEXT_FILE_PATH = "/scratch/users/s214/lab3/raw_text.pkl"
#SUBJECT2_DATA_PATH = "/scratch/users/s214/lab3/subject2/"
#SUBJECT3_DATA_PATH = "/scratch/users/s214/lab3/subject3/"

# helper function

def load_embedding_pickle(pkl_path):
    ''' 
    load the embedding pickle file
    '''
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    train_dict = data["train"]
    test_dict = data["test"]

    return train_dict, test_dict

def split_train_valid_storywise(train_dict, valid_ratio=0.2, random_state=1):

    '''
    train-valid splits for cross-validation on the story-level
    '''
    story_names = sorted(train_dict.keys())
    rng = np.random.default_rng(random_state)
    shuffled = story_names.copy()
    rng.shuffle(shuffled)

    n_valid = max(1, int(len(shuffled) * valid_ratio))
    valid_stories = sorted(shuffled[:n_valid])
    train_stories = sorted(shuffled[n_valid:])

    return train_stories, valid_stories

def stack_X_from_story_dict(story_dict, story_order, dtype=np.float32):
    X_list = []
    for story in story_order:
        X_story = np.asarray(story_dict[story], dtype=dtype)
        X_list.append(X_story)
    X = np.vstack(X_list)
    return X

def check_story_shapes(subject_dir, story_dict, story_order):
    for story in story_order:
        y_path = os.path.join(subject_dir, f"{story}.npy")
        if not os.path.exists(y_path):
            raise FileNotFoundError(f"Missing Y file for story: {story}")

        X_story = story_dict[story]
        Y_story = np.load(y_path, mmap_mode="r")

        if X_story.shape[0] != Y_story.shape[0]:
            raise ValueError(
                f"Time mismatch for story '{story}': "
                f"X has {X_story.shape[0]} rows but Y has {Y_story.shape[0]} rows"
            )


def load_Y_block_from_stories(subject_dir, story_order, voxel_start, voxel_end, dtype=np.float32):
    """
    Read one voxel block across multiple stories and stack along time axis.
    Output shape: (sum_T_over_stories, block_size)
    """
    Y_blocks = []

    for story in story_order:
        y_path = os.path.join(subject_dir, f"{story}.npy")
        Y_story = np.load(y_path, mmap_mode="r")   # shape: (T_story, V)
        Y_block_story = np.asarray(Y_story[:, voxel_start:voxel_end], dtype=dtype)
        Y_blocks.append(Y_block_story)

    Y_block = np.vstack(Y_blocks)
    return Y_block

def get_num_voxels(subject_dir, example_story):
    y_path = os.path.join(subject_dir, f"{example_story}.npy")
    Y = np.load(y_path, mmap_mode="r")
    return Y.shape[1]


def zscore_train_apply(train_mat, other_mat, eps=1e-8):
    mu = train_mat.mean(axis=0, keepdims=True)
    sd = train_mat.std(axis=0, keepdims=True)
    sd = np.where(sd < eps, 1.0, sd)
    return (train_mat - mu) / sd, (other_mat - mu) / sd, mu, sd


def corrcoef_by_column(y_true, y_pred, eps=1e-8):
    yt = y_true - y_true.mean(axis=0, keepdims=True)
    yp = y_pred - y_pred.mean(axis=0, keepdims=True)

    num = np.sum(yt * yp, axis=0)
    den = np.sqrt(np.sum(yt ** 2, axis=0) * np.sum(yp ** 2, axis=0))
    cc = num / np.maximum(den, eps)
    cc = np.nan_to_num(cc, nan=0.0, posinf=0.0, neginf=0.0)
    return cc


def summarize_cc(cc):
    cc = np.asarray(cc)
    return {
        "mean_cc": float(np.mean(cc)),
        "median_cc": float(np.median(cc)),
        "top_1pct_cc": float(np.percentile(cc, 99)),
        "top_5pct_cc": float(np.percentile(cc, 95)),
        "var_cc": float(np.var(cc)),
    }

# voxel block reader
def iter_voxel_blocks_from_story_files(subject_dir, story_order, block_size=2000):
    n_voxels = get_num_voxels(subject_dir, story_order[0])

    for start in range(0, n_voxels, block_size):
        end = min(start + block_size, n_voxels)
        Y_block = load_Y_block_from_stories(subject_dir, story_order, start, end)
        yield start, end, Y_block



# alpha selection
def select_global_alpha_storywise(
    X_train,
    X_valid,
    subject_dir,
    train_stories,
    valid_stories,
    alphas,
    block_size=2000,
    n_voxels=None
):
    """
    Select the best ridge alpha using the train/validation split, by iterating through voxel blocks
    We choose global alpha that maximizes the average correlation across all voxels in the validation set.
    
    Selection workflow:
    1. Z-score X_train and X_valid once at the beginning (same X for all blocks).
    2. For each voxel block:
        a. Load the corresponding Y block for the train and valid stories.
        b. Z-score the Y blocks using the train block stats.
        c. Compute ridge regression correlations for all candidate alphas.
        d. Accumulate the sum of correlations and count of voxels for each alpha.
    3. After processing all blocks, compute the mean correlation for each alpha and select the best one.

    """
    # z-score X once
    Xtr_z, Xva_z, _, _ = zscore_train_apply(X_train, X_valid)

    alpha_cc_sum = {a: 0.0 for a in alphas}
    alpha_voxel_count = {a: 0 for a in alphas}

    # Determine number of voxels from the first story if not provided
    if n_voxels is None:
        n_voxels = get_num_voxels(subject_dir, train_stories[0])

    for start in range(0, n_voxels, block_size):
        print(f"Processing voxels {start} to {min(start + block_size, n_voxels)}...")
        end = min(start + block_size, n_voxels)

        Ytr_blk = load_Y_block_from_stories(subject_dir, train_stories, start, end)
        Yva_blk = load_Y_block_from_stories(subject_dir, valid_stories, start, end)

        Ytr_z, Yva_z, _, _ = zscore_train_apply(Ytr_blk, Yva_blk)

        Rcorrs = ridge_corr(
            Xtr_z,
            Xva_z,
            Ytr_z,
            Yva_z,
            alphas=np.array(alphas),
            normalpha=False,
            use_corr=True
        )

        for i, a in enumerate(alphas):
            cc_blk = np.asarray(Rcorrs[i])
            alpha_cc_sum[a] += cc_blk.sum()
            alpha_voxel_count[a] += cc_blk.size

        del Ytr_blk, Yva_blk, Ytr_z, Yva_z, Rcorrs
        gc.collect()

    alpha_mean_cc = {
        a: alpha_cc_sum[a] / max(alpha_voxel_count[a], 1)
        for a in alphas
    }

    best_alpha = max(alpha_mean_cc, key=alpha_mean_cc.get)
    return best_alpha, alpha_mean_cc

# fit the ridge regression with best alpha
def evaluate_test_storywise(
    X_train_full,
    X_test,
    subject_dir,
    train_full_stories,
    test_stories,
    best_alpha,
    embedding_name,
    subject_name,
    results_dir,
    block_size=2000,
    save_y_stats=False,   # optional: whether to save per-block y_mu/y_sd
    n_voxels=None # optional: number of voxels, if None will be determined from the first story. Set the number of voxels manually for debugging
):
    """
    Fit the final ridge regression model on the full training stories using the selected alpha, and evaluate on the test stories.

    """
    os.makedirs(results_dir, exist_ok=True)

    Xtr_z, Xte_z, x_mu, x_sd = zscore_train_apply(X_train_full, X_test)

    all_test_cc = []
    if n_voxels is None:
        n_voxels = get_num_voxels(subject_dir, train_full_stories[0])

    # one unified model object
    model_data = {
        "embedding_name": embedding_name,
        "subject": subject_name,
        "best_alpha": float(best_alpha),
        "block_size": int(block_size),
        "n_voxels": int(n_voxels),
        "n_features": int(Xtr_z.shape[1]),
        "train_full_stories": list(train_full_stories),
        "test_stories": list(test_stories),
        "x_mu": x_mu.astype(np.float32),
        "x_sd": x_sd.astype(np.float32),
        "blocks": []
    }

    for start in range(0, n_voxels, block_size):
        end = min(start + block_size, n_voxels)
        print(f"Evaluating voxels {start} to {end}...")

        Ytr_blk = load_Y_block_from_stories(subject_dir, train_full_stories, start, end)
        Yte_blk = load_Y_block_from_stories(subject_dir, test_stories, start, end)

        Ytr_z, Yte_z, y_mu, y_sd = zscore_train_apply(Ytr_blk, Yte_blk)

        W_blk = ridge(
            Xtr_z,
            Ytr_z,
            alpha=best_alpha,
            normalpha=False
        )

        Yte_pred = Xte_z @ W_blk
        cc_blk = corrcoef_by_column(Yte_z, Yte_pred)
        all_test_cc.append(cc_blk)

        # save this block into the unified object
        block_info = {
            "voxel_start": int(start),
            "voxel_end": int(end),
            "weights": W_blk.astype(np.float32),
            "test_cc_block": cc_blk.astype(np.float32),
        }

        if save_y_stats:
            block_info["y_mu"] = y_mu.astype(np.float32)
            block_info["y_sd"] = y_sd.astype(np.float32)

        model_data["blocks"].append(block_info)

        del Ytr_blk, Yte_blk, Ytr_z, Yte_z, W_blk, Yte_pred, cc_blk, y_mu, y_sd
        gc.collect()

    all_test_cc = np.concatenate(all_test_cc)
    summary = summarize_cc(all_test_cc)

    model_data["test_cc_all"] = all_test_cc.astype(np.float32)
    model_data["summary"] = summary

    # save one single file
    model_path = os.path.join(
        results_dir,
        f"{embedding_name}_{subject_name}_model.pkl"
    )

    with open(model_path, "wb") as f:
        pickle.dump(model_data, f, protocol=pickle.HIGHEST_PROTOCOL)

    return all_test_cc, summary, model_path


def run_ridge_pipeline(embedding_name,
                        subject_name, 
                        results_dir,
                        embedding_path,
                        subject_data_path,
                        alphas=np.logspace(1, 4, num=8),
                        valid_ratio=0.2,
                        random_state=1,
                        block_size=2000,
                        n_voxels=None
                        ):
    """
    Run the full ridge-regression pipeline for one embedding and one subject.

    The pipeline performs the following steps:
    1. Load the precomputed train/test embedding dictionaries from ``embedding_path``.
    2. Split the training stories into train and validation sets.
    3. Verify that the embedding time dimension matches the subject response files.
    4. Stack story-level embedding matrices into train, validation, test, and full-train arrays.
    5. Select the best ridge ``alpha`` using the train/validation split.
    6. Fit the final model on the full training stories and evaluate it on the test stories.
    7. Save the fitted model, voxel-block weights, and test correlation results to ``results_dir``.

    Parameters
    ----------
    embedding_name : str
        Name of the embedding being evaluated; used for logging and output filenames.
    subject_name : str
        Subject identifier, such as ``"subject2"`` or ``"subject3"``.
    results_dir : str
        Directory where the serialized model and evaluation outputs will be written.
    embedding_path : str
        Path to a pickle file containing ``{"train": ..., "test": ...}`` embedding dictionaries.
    subject_data_path : str
        Directory containing the subject's ``.npy`` response files, one per story.
    alphas : array-like, optional
        Candidate ridge regularization strengths to evaluate during validation.
    valid_ratio : float, optional
        Fraction of training stories reserved for validation during alpha selection.
    random_state : int, optional
        Random seed used when shuffling stories before splitting.
    block_size : int, optional
        Number of voxels to process per block when fitting and evaluating.
    n_voxels : int or None, optional
        If provided, limit processing to the first ``n_voxels`` voxels; otherwise infer the total
        number of voxels from the first response file.

    Returns
    -------
    None
        Results are printed to stdout and saved as a pickle file in ``results_dir``.
    """
    print(f"Running {embedding_name} for {subject_name}")

    # Step 1: Load embedding
    train_dict, test_dict = load_embedding_pickle(embedding_path)

    # Step 2: train-valid split
    train_story_list, valid_story_list = split_train_valid_storywise(train_dict, valid_ratio=valid_ratio, random_state=random_state)
    test_story_list = sorted(test_dict.keys())
    train_full_story_list = sorted(train_dict.keys())

    # Step 3: check shapes
    check_story_shapes(subject_data_path, train_dict, train_story_list)
    check_story_shapes(subject_data_path, train_dict, valid_story_list)
    check_story_shapes(subject_data_path, test_dict, test_story_list)

    # Step 4: stack X for train/valid/test
    X_train = stack_X_from_story_dict(train_dict, train_story_list)
    X_valid = stack_X_from_story_dict(train_dict, valid_story_list)
    X_test = stack_X_from_story_dict(test_dict, test_story_list)
    X_train_full = stack_X_from_story_dict(train_dict, train_full_story_list)

    print(f"X_train shape: {X_train.shape}, X_valid shape: {X_valid.shape}, X_test shape: {X_test.shape}")

    # Step 5: alpha selection
    best_alpha, alpha_mean_cc = select_global_alpha_storywise(
        X_train,
        X_valid,
        subject_data_path,
        train_story_list,
        valid_story_list,
        alphas=alphas,
        block_size=block_size,
        n_voxels=n_voxels
    )
    print(f"Best alpha: {best_alpha}")
    print(f"Alpha mean CC: {alpha_mean_cc}")

    # Step 6: evaluate on test set with best alpha
    test_cc, summary, model_path = evaluate_test_storywise(
        X_train_full,
        X_test,
        subject_data_path,
        train_full_story_list,
        test_story_list,
        best_alpha,
        embedding_name,
        subject_name,
        results_dir,
        block_size=block_size,
        save_y_stats=False,
        n_voxels=n_voxels
    )
    print(f"Test CC summary: {summary}")
    print(f"Model saved to: {model_path}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--embedding", type=str, required=True)
    parser.add_argument("--subject", type=str, required=True)
    parser.add_argument("--results_dir", type=str, required=True)
    parser.add_argument("--embedding_path", type=str, required=True)

    # options for alpha selection and voxel block size
    parser.add_argument("--valid_ratio", type=float, default=0.2, help="Ratio of training data to use for validation during alpha selection")
    parser.add_argument("--random_state", type=int, default=1, help="Random seed for reproducibility of train-valid split")
    parser.add_argument("--block_size", type=int, default=2000, help="Number of voxels to process in each block during alpha selection and test evaluation")
    parser.add_argument("--n_voxels", type=int, default=None, help="Total number of voxels. If not provided, it will be determined from the first story's Y file. Set this manually for debugging or if you want to limit the number of voxels processed.")

    args = parser.parse_args()

    embedding_name = args.embedding
    subject_name = args.subject
    results_dir = args.results_dir
    embedding_path = args.embedding_path
    


    run_ridge_pipeline(
        embedding_name=embedding_name,
        subject_name=subject_name,
        results_dir=results_dir,
        embedding_path= embedding_path,
        subject_data_path=os.path.join(SUBJECT2_DATA_PATH[:-1] if subject_name == "subject2" else SUBJECT3_DATA_PATH[:-1]),
        valid_ratio=args.valid_ratio,
        random_state=args.random_state,
        block_size=args.block_size,
        n_voxels=args.n_voxels
    )

if __name__ == "__main__":
    main()
