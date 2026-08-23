import argparse
import os
import pickle
from pathlib import Path

import torch
from transformers import BertTokenizerFast

from data import extract_embeddings_for_stories
from fine_tune_bert import load_config, load_finetuned_encoder
from get_embedding_bow import make_data, make_downsampled_trimmed_embedding, make_lagged, make_splits


DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(__file__),
    "configs",
    "config_bert_lora_exp001.yaml",
)


def get_bert_lora_embedding(
    config_path=DEFAULT_CONFIG_PATH,
    output_path=None,
    test_size=0.3,
    random_state=1,
    delays=(1, 2, 3, 4),
):
    """Export one fine-tuned BERT experiment in the same format as the 3.1 embeddings."""
    config = load_config(config_path)
    repo_root = Path(__file__).resolve().parent.parent

    experiment_name = config["experiment"]["name"]
    base_model_name = config["model"]["base_model_name"]
    raw_text_path = config["data"]["raw_text_path"]

    adapter_dir = config["output"]["adapter_dir"]
    cache_dir = config["output"]["cache_dir"]
    heavy_output_root = config["output"].get("heavy_output_root", "results")

    if not os.path.isabs(adapter_dir):
        adapter_dir = str(repo_root / adapter_dir)
    if not os.path.isabs(cache_dir):
        cache_dir = str(repo_root / cache_dir)
    heavy_output_root = Path(heavy_output_root)
    if not heavy_output_root.is_absolute():
        heavy_output_root = repo_root / heavy_output_root

    if output_path is None:
        output_path = heavy_output_root / f"{experiment_name}_embedding.pkl"
    else:
        output_path = Path(output_path)
        if not output_path.is_absolute():
            output_path = repo_root / output_path

    print("Loading data and getting final story list...")
    # step 1: load the data and get the final story list
    raw_data, final_story_list = make_data(text_file_path=raw_text_path)

    print(f"Making train and test splits...")
    # step 2: split the story list into train and test sets
    train_stories, test_stories = make_splits(
        final_story_list,
        test_size=test_size,
        random_state=random_state,
    )

    
    print(f"Making BERT LoRA embedding for train and test sets...")
    # step 3: load the fine-tuned BERT model and create BERT embeddings for all words in each story
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = BertTokenizerFast.from_pretrained(base_model_name, cache_dir=cache_dir)
    model = load_finetuned_encoder(
        adapter_dir,
        base_model_name=base_model_name,
        cache_dir=cache_dir,
    )
    model.to(device)

    train_embeddings = extract_embeddings_for_stories(
        raw_data,
        train_stories,
        tokenizer,
        model,
        device=device,
        max_length=config["data"]["max_length"],
        stride=config["data"]["stride"],
        # Keep the original word positions so the time alignment stays intact.
        filter_empty_tokens=False,
    )

    test_embeddings = extract_embeddings_for_stories(
        raw_data,
        test_stories,
        tokenizer,
        model,
        device=device,
        max_length=config["data"]["max_length"],
        stride=config["data"]["stride"],
        filter_empty_tokens=False,
    )

    # step 4: make the downsampled and trimmed embedding of the stories, using the downsampled word vectors
    train_embeddings = make_downsampled_trimmed_embedding(train_embeddings, raw_data)
    test_embeddings = make_downsampled_trimmed_embedding(test_embeddings, raw_data)

    # step 5: make the lagged embedding of the stories, using the downsampled and trimmed embedding
    train_embeddings = make_lagged(train_embeddings, list(delays))
    test_embeddings = make_lagged(test_embeddings, list(delays))

    # return a dictionary of {story: lagged embedding} for both train and test sets and saved to pickle files
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bert_embedding = {"train": train_embeddings, "test": test_embeddings}
    with open(output_path, "wb") as file:
        pickle.dump(bert_embedding, file, protocol=pickle.HIGHEST_PROTOCOL)

    # Check the shapes of the final embeddings for one story in train and test sets
    example_train_story = train_stories[0]
    example_test_story = test_stories[0]
    print(f"Shape of final embedding for example train story '{example_train_story}': {train_embeddings[example_train_story].shape}")
    print(f"Shape of final embedding for example test story '{example_test_story}': {test_embeddings[example_test_story].shape}")
    print("saved_to:", output_path)

    return bert_embedding


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "config_path",
        nargs="?",
        default=DEFAULT_CONFIG_PATH,
    )
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--test_size", type=float, default=0.3)
    parser.add_argument("--random_state", type=int, default=1)
    args = parser.parse_args()

    get_bert_lora_embedding(
        config_path=args.config_path,
        output_path=args.output_path,
        test_size=args.test_size,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
