import argparse
import json
import os
import random

import numpy as np
import torch
from peft import PeftModel
from transformers import BertForMaskedLM, BertTokenizerFast

from data import build_mlm_dataloader, build_story_texts, list_story_names, load_raw_text_data
from fine_tune_bert import load_config

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def evaluate_model(model, batches, device):
    """Compute the mean MLM loss over a fixed batch list."""
    model.to(device)
    model.eval()

    losses = []
    with torch.inference_mode():
        for batch in batches:
            batch = {key: value.to(device) for key, value in batch.items()}
            loss = model(**batch).loss
            losses.append(loss.item())

    return float(np.mean(losses))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "config_path",
        nargs="?",
        default="configs/config_bert_lora_exp001.yaml",
    )
    parser.add_argument("--num_holdout_stories", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--stride", type=int, default=64)
    args = parser.parse_args()

    config = load_config(args.config_path)
    seed = config["experiment"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    raw_data = load_raw_text_data(config["data"]["raw_text_path"])
    stories = list_story_names(raw_data)
    random.shuffle(stories)
    holdout_stories = stories[: args.num_holdout_stories]

    story_texts = build_story_texts(
        raw_data,
        stories=holdout_stories,
        filter_empty_tokens=config["data"]["filter_empty_tokens"],
    )

    tokenizer = BertTokenizerFast.from_pretrained(config["model"]["base_model_name"])
    dataloader = build_mlm_dataloader(
        story_texts,
        tokenizer,
        batch_size=args.batch_size,
        max_length=args.max_length,
        stride=args.stride,
        min_chunk_length=config["data"]["min_chunk_length"],
        mlm_probability=config["training"]["mlm_probability"],
        shuffle=False,
    )

    # Materialize the batches once so both models see the same masked tokens.
    batches = []
    for batch in dataloader:
        batches.append({key: value.clone() for key, value in batch.items()})

    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_model_name = config["model"]["base_model_name"]
    adapter_dir = config["output"]["adapter_dir"]
    output_root = config["output"]["output_root"]
    if not os.path.isabs(adapter_dir):
        adapter_dir = os.path.join(REPO_ROOT, adapter_dir)
    if not os.path.isabs(output_root):
        output_root = os.path.join(REPO_ROOT, output_root)
    eval_dir = os.path.join(output_root, "evaluation")
    os.makedirs(eval_dir, exist_ok=True)

    pretrained_model = BertForMaskedLM.from_pretrained(base_model_name)
    pretrained_loss = evaluate_model(pretrained_model, batches, device)

    finetuned_base = BertForMaskedLM.from_pretrained(base_model_name)
    finetuned_model = PeftModel.from_pretrained(finetuned_base, adapter_dir)
    finetuned_loss = evaluate_model(finetuned_model, batches, device)

    results = {
        "experiment_name": config["experiment"]["name"],
        "config_path": args.config_path,
        "holdout_stories": holdout_stories,
        "num_batches": len(batches),
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "stride": args.stride,
        "pretrained_mlm_loss": pretrained_loss,
        "finetuned_mlm_loss": finetuned_loss,
        "loss_delta": pretrained_loss - finetuned_loss,
    }

    output_path = os.path.join(eval_dir, "heldout_mlm_eval.json")
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    print("holdout_stories:", holdout_stories)
    print("num_batches:", len(batches))
    print(f"pretrained_mlm_loss: {pretrained_loss:.4f}")
    print(f"finetuned_mlm_loss: {finetuned_loss:.4f}")
    print(f"loss_delta: {pretrained_loss - finetuned_loss:.4f}")
    print("saved_to:", output_path)


if __name__ == "__main__":
    main()
