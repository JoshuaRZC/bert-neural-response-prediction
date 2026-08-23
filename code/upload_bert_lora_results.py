import argparse
from pathlib import Path

from huggingface_hub import upload_file, upload_folder

from fine_tune_bert import load_config


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPO_ID = "stat214-lab3-group7/stat214-fmri-results"


def main():
    """Upload one experiment's embedding and ridge models to Hugging Face."""
    parser = argparse.ArgumentParser()
    parser.add_argument("config_path", nargs="?", default="configs/config_bert_lora_exp001.yaml")
    parser.add_argument("--repo_id", default=None)
    parser.add_argument("--include_analysis", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config_path)
    experiment_name = config["experiment"]["name"]
    heavy_output_root = Path(config["output"].get("heavy_output_root", "results"))
    if not heavy_output_root.is_absolute():
        heavy_output_root = REPO_ROOT / heavy_output_root

    repo_id = args.repo_id or config["huggingface"]["repo_id"] or DEFAULT_REPO_ID

    embedding_path = heavy_output_root / f"{experiment_name}_embedding.pkl"
    subject2_dir = heavy_output_root / f"{experiment_name}_subject2"
    subject3_dir = heavy_output_root / f"{experiment_name}_subject3"
    analysis_dir = REPO_ROOT / "results" / experiment_name / "analysis"

    required = {
        "embedding": embedding_path,
        "subject2_dir": subject2_dir,
        "subject3_dir": subject3_dir,
    }
    missing = [name for name, path in required.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required files or folders: {missing}")

    print("repo_id:", repo_id)
    print("experiment_name:", experiment_name)

    # Keep the HF layout aligned with the template your teammate wrote.
    upload_file(
        repo_id=repo_id,
        repo_type="model",
        path_or_fileobj=str(embedding_path),
        path_in_repo=f"embeddings/{experiment_name}_embedding.pkl",
    )
    print("uploaded:", f"embeddings/{experiment_name}_embedding.pkl")

    upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(subject2_dir),
        path_in_repo=f"models/{experiment_name}_subject2",
    )
    print("uploaded:", f"models/{experiment_name}_subject2")

    upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(subject3_dir),
        path_in_repo=f"models/{experiment_name}_subject3",
    )
    print("uploaded:", f"models/{experiment_name}_subject3")

    if args.include_analysis and analysis_dir.exists():
        upload_folder(
            repo_id=repo_id,
            repo_type="model",
            folder_path=str(analysis_dir),
            path_in_repo=f"analysis/{experiment_name}",
        )
        print("uploaded:", f"analysis/{experiment_name}")


if __name__ == "__main__":
    main()
