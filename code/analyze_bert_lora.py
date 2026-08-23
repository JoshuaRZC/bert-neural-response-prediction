import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from fine_tune_bert import load_config
from run_ridge_pipeline import corrcoef_by_column, load_Y_block_from_stories, load_embedding_pickle


REPO_ROOT = Path(__file__).resolve().parent.parent
SUBJECT_DIRS = {
    "subject2": "/ocean/projects/mth250011p/shared/215a/final_project/data/subject2",
    "subject3": "/ocean/projects/mth250011p/shared/215a/final_project/data/subject3",
}


def load_json(path):
    """Load one json file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_pickle(path):
    """Load one pickle file."""
    with open(path, "rb") as f:
        return pickle.load(f)


def summarize_models(model_paths):
    """Collect the main ridge summary metrics for each subject."""
    rows = []
    for subject, model_path in model_paths.items():
        model_data = load_pickle(model_path)
        summary = model_data["summary"]
        rows.append(
            {
                "subject": subject,
                "embedding": model_data["embedding_name"],
                "best_alpha": model_data["best_alpha"],
                "n_voxels": model_data["n_voxels"],
                "n_features": model_data["n_features"],
                "mean_cc": summary["mean_cc"],
                "median_cc": summary["median_cc"],
                "top_1pct_cc": summary["top_1pct_cc"],
                "top_5pct_cc": summary["top_5pct_cc"],
                "var_cc": summary["var_cc"],
                "n_test_stories": len(model_data["test_stories"]),
            }
        )
    return pd.DataFrame(rows)


def voxel_subset_stability(cc_all, n_splits=5, seed=42):
    """Check whether voxel-level results are stable across subsets."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(cc_all))
    rng.shuffle(idx)

    rows = []
    for split_idx, split in enumerate(np.array_split(idx, n_splits), start=1):
        cc = cc_all[split]
        rows.append(
            {
                "split": split_idx,
                "n_voxels": len(split),
                "mean_cc": float(np.mean(cc)),
                "median_cc": float(np.median(cc)),
                "top_1pct_cc": float(np.percentile(cc, 99)),
                "top_5pct_cc": float(np.percentile(cc, 95)),
                "var_cc": float(np.var(cc)),
            }
        )
    return pd.DataFrame(rows)


def load_single_story_y_block(subject_dir, story, voxel_start, voxel_end, dtype=np.float32):
    """Load one story's Y values for a voxel block."""
    y_path = Path(subject_dir) / f"{story}.npy"
    y_story = np.load(y_path, mmap_mode="r")
    return np.asarray(y_story[:, voxel_start:voxel_end], dtype=dtype)


def evaluate_story_stability_from_saved_model(model_path, embedding_path, subject_dir, save_path=None):
    """Evaluate story-level CC using one saved ridge model."""
    model_data = load_pickle(model_path)
    _, test_dict = load_embedding_pickle(embedding_path)

    train_full_stories = model_data["train_full_stories"]
    test_stories = model_data["test_stories"]
    x_mu = model_data["x_mu"]
    x_sd = model_data["x_sd"]
    blocks = model_data["blocks"]

    story_rows = []
    for story in test_stories:
        x_story = np.asarray(test_dict[story], dtype=np.float32)
        x_story_z = (x_story - x_mu) / x_sd
        cc_blocks = []

        for block in blocks:
            start = block["voxel_start"]
            end = block["voxel_end"]
            weights = block["weights"]

            y_train_block = load_Y_block_from_stories(
                subject_dir=subject_dir,
                story_order=train_full_stories,
                voxel_start=start,
                voxel_end=end,
                dtype=np.float32,
            )
            y_story_block = load_single_story_y_block(
                subject_dir=subject_dir,
                story=story,
                voxel_start=start,
                voxel_end=end,
                dtype=np.float32,
            )

            # Reuse the training block stats so each story is scored on the same scale.
            y_mean = y_train_block.mean(axis=0, keepdims=True)
            y_std = y_train_block.std(axis=0, keepdims=True)
            y_std = np.where(y_std < 1e-8, 1.0, y_std)
            y_story_z = (y_story_block - y_mean) / y_std
            y_pred = x_story_z @ weights
            cc_blocks.append(corrcoef_by_column(y_story_z, y_pred))

        cc_story = np.concatenate(cc_blocks)
        story_rows.append(
            {
                "story": story,
                "mean_cc": float(np.mean(cc_story)),
                "median_cc": float(np.median(cc_story)),
                "top_1pct_cc": float(np.percentile(cc_story, 99)),
                "top_5pct_cc": float(np.percentile(cc_story, 95)),
                "var_cc": float(np.var(cc_story)),
            }
        )

    story_df = pd.DataFrame(story_rows).sort_values("mean_cc", ascending=False).reset_index(drop=True)
    if save_path is not None:
        story_df.to_csv(save_path, index=False)
    return story_df


def resolve_experiment_paths(config):
    """Build the file layout for one experiment from its config."""
    experiment_name = config["experiment"]["name"]
    output_root = Path(config["output"]["output_root"])
    heavy_output_root = Path(config["output"].get("heavy_output_root", "results"))
    if not output_root.is_absolute():
        output_root = REPO_ROOT / output_root
    if not heavy_output_root.is_absolute():
        heavy_output_root = REPO_ROOT / heavy_output_root

    experiment_dir = output_root
    analysis_dir = experiment_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    return {
        "experiment_name": experiment_name,
        "experiment_dir": experiment_dir,
        "analysis_dir": analysis_dir,
        "train_log_path": experiment_dir / "logs" / "train_losses.json",
        "mlm_eval_path": experiment_dir / "evaluation" / "heldout_mlm_eval.json",
        "embedding_path": heavy_output_root / f"{experiment_name}_embedding.pkl",
        "model_paths": {
            "subject2": heavy_output_root / f"{experiment_name}_subject2" / f"{experiment_name}_subject2_model.pkl",
            "subject3": heavy_output_root / f"{experiment_name}_subject3" / f"{experiment_name}_subject3_model.pkl",
        },
    }


def build_story_split_info(model_data):
    """Save the train/test story split for each subject."""
    split_info = {}
    for subject in ["subject2", "subject3"]:
        train_stories = list(model_data[subject]["train_full_stories"])
        test_stories = list(model_data[subject]["test_stories"])
        split_info[subject] = {
            "n_train_stories": len(train_stories),
            "n_test_stories": len(test_stories),
            "train_stories": train_stories,
            "test_stories": test_stories,
        }

    split_info["shared_split"] = (
        split_info["subject2"]["train_stories"] == split_info["subject3"]["train_stories"]
        and split_info["subject2"]["test_stories"] == split_info["subject3"]["test_stories"]
    )

    return split_info


def write_summary_json(config, analysis_dir, mlm_eval, summary_df, top_voxel_df, split_info):
    """Save one compact summary file for later experiment comparison."""
    rows_by_subject = {row["subject"]: row for row in summary_df.to_dict(orient="records")}
    top_by_subject = {row["subject"]: row for row in top_voxel_df.to_dict(orient="records")}

    summary = {
        "experiment_name": config["experiment"]["name"],
        "config_path": str(config.get("_config_path", "")),
        "seed": config["experiment"]["seed"],
        "lora": config["lora"],
        "training": {
            "epochs": config["training"]["epochs"],
            "learning_rate": config["training"]["learning_rate"],
            "batch_size": config["training"]["batch_size"],
            "weight_decay": config["training"]["weight_decay"],
        },
        "mlm": {
            "pretrained_mlm_loss": mlm_eval["pretrained_mlm_loss"],
            "finetuned_mlm_loss": mlm_eval["finetuned_mlm_loss"],
            "loss_delta": mlm_eval["loss_delta"],
        },
        "story_split": {
            "shared_split": split_info["shared_split"],
            "subject2": {
                "n_train_stories": split_info["subject2"]["n_train_stories"],
                "n_test_stories": split_info["subject2"]["n_test_stories"],
            },
            "subject3": {
                "n_train_stories": split_info["subject3"]["n_train_stories"],
                "n_test_stories": split_info["subject3"]["n_test_stories"],
            },
        },
        "subject2": {
            "best_alpha": rows_by_subject["subject2"]["best_alpha"],
            "mean_cc": rows_by_subject["subject2"]["mean_cc"],
            "median_cc": rows_by_subject["subject2"]["median_cc"],
            "top_1pct_cc": rows_by_subject["subject2"]["top_1pct_cc"],
            "top_5pct_cc": rows_by_subject["subject2"]["top_5pct_cc"],
            "var_cc": rows_by_subject["subject2"]["var_cc"],
            "positive_cc_fraction": top_by_subject["subject2"]["positive_cc_fraction"],
        },
        "subject3": {
            "best_alpha": rows_by_subject["subject3"]["best_alpha"],
            "mean_cc": rows_by_subject["subject3"]["mean_cc"],
            "median_cc": rows_by_subject["subject3"]["median_cc"],
            "top_1pct_cc": rows_by_subject["subject3"]["top_1pct_cc"],
            "top_5pct_cc": rows_by_subject["subject3"]["top_5pct_cc"],
            "var_cc": rows_by_subject["subject3"]["var_cc"],
            "positive_cc_fraction": top_by_subject["subject3"]["positive_cc_fraction"],
        },
    }

    summary_path = analysis_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary_path


def main():
    """Save the main analysis tables for one BERT LoRA experiment."""
    parser = argparse.ArgumentParser()
    parser.add_argument("config_path", nargs="?", default="configs/config_bert_lora_exp001.yaml")
    parser.add_argument("--story_stability", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config_path)
    config["_config_path"] = args.config_path
    paths = resolve_experiment_paths(config)

    required_paths = {
        "train_log": paths["train_log_path"],
        "mlm_eval": paths["mlm_eval_path"],
        "subject2_model": paths["model_paths"]["subject2"],
        "subject3_model": paths["model_paths"]["subject3"],
    }
    if args.story_stability:
        required_paths["embedding"] = paths["embedding_path"]

    missing = [name for name, path in required_paths.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required files: {missing}")

    train_log = load_json(paths["train_log_path"])
    mlm_eval = load_json(paths["mlm_eval_path"])
    model_data = {subject: load_pickle(path) for subject, path in paths["model_paths"].items()}
    split_info = build_story_split_info(model_data)

    train_df = pd.DataFrame(
        {
            "epoch": np.arange(1, len(train_log["epoch_losses"]) + 1),
            "loss": train_log["epoch_losses"],
        }
    )
    train_df.to_csv(paths["analysis_dir"] / "training_losses.csv", index=False)

    mlm_df = pd.DataFrame(
        [
            {"model": "pretrained", "mlm_loss": mlm_eval["pretrained_mlm_loss"]},
            {"model": "finetuned", "mlm_loss": mlm_eval["finetuned_mlm_loss"]},
        ]
    )
    mlm_df.to_csv(paths["analysis_dir"] / "mlm_summary.csv", index=False)

    summary_df = summarize_models(paths["model_paths"])
    summary_df.to_csv(paths["analysis_dir"] / "ridge_summary.csv", index=False)

    top_voxel_rows = []
    for subject in ["subject2", "subject3"]:
        cc_all = model_data[subject]["test_cc_all"]
        np.save(paths["analysis_dir"] / f"{subject}_test_cc_all.npy", cc_all)
        top_voxel_rows.append(
            {
                "subject": subject,
                "n_voxels": len(cc_all),
                "positive_cc_fraction": float(np.mean(cc_all > 0)),
                "n_top_5pct": int(np.sum(cc_all >= np.percentile(cc_all, 95))),
                "n_top_1pct": int(np.sum(cc_all >= np.percentile(cc_all, 99))),
                "max_cc": float(np.max(cc_all)),
                "min_cc": float(np.min(cc_all)),
            }
        )
    top_voxel_df = pd.DataFrame(top_voxel_rows)
    top_voxel_df.to_csv(paths["analysis_dir"] / "top_voxel_stats.csv", index=False)

    stability_rows = []
    for subject in ["subject2", "subject3"]:
        df = voxel_subset_stability(model_data[subject]["test_cc_all"], n_splits=5, seed=42)
        df["subject"] = subject
        stability_rows.append(df)
    stability_df = pd.concat(stability_rows, ignore_index=True)
    stability_df["se_cc"] = np.sqrt(stability_df["var_cc"] / stability_df["n_voxels"])
    stability_df.to_csv(paths["analysis_dir"] / "voxel_subset_stability.csv", index=False)

    with open(paths["analysis_dir"] / "story_split.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2)

    if args.story_stability:
        for subject in ["subject2", "subject3"]:
            evaluate_story_stability_from_saved_model(
                model_path=paths["model_paths"][subject],
                embedding_path=paths["embedding_path"],
                subject_dir=SUBJECT_DIRS[subject],
                save_path=paths["analysis_dir"] / f"{subject}_story_stability.csv",
            )

    summary_path = write_summary_json(
        config,
        paths["analysis_dir"],
        mlm_eval,
        summary_df,
        top_voxel_df,
        split_info,
    )

    print("analysis_dir:", paths["analysis_dir"])
    print("summary_json:", summary_path)


if __name__ == "__main__":
    main()
