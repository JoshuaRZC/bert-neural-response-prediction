import json
import os
import random
import sys

import numpy as np
import torch
import yaml
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import BertForMaskedLM, BertTokenizerFast

from data import (
    build_mlm_dataloader,
    build_story_texts,
    load_raw_text_data,
)


DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(__file__),
    "configs",
    "config_bert_lora_exp001.yaml",
)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config(config_path):
    """Load one experiment config file."""
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def train_bert(
    model,
    dataloader,
    epochs=3,
    lr=2e-4,
    weight_decay=0.01,
    gradient_accumulation_steps=1,
    max_grad_norm=1.0,
    device="cuda",
):
    """Train a LoRA-wrapped BERT MLM model and return the epoch losses."""
    model.to(device)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    epoch_losses = []

    for epoch in range(epochs):
        total_loss = 0.0
        num_steps = 0
        optimizer.zero_grad()

        for step, batch in enumerate(dataloader):
            batch = {key: value.to(device) for key, value in batch.items()}
            loss = model(**batch).loss
            loss = loss / gradient_accumulation_steps
            loss.backward()

            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

            if (step + 1) % gradient_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()

            total_loss += loss.item() * gradient_accumulation_steps
            num_steps += 1

        # Handle the last partial accumulation step.
        if num_steps % gradient_accumulation_steps != 0:
            optimizer.step()
            optimizer.zero_grad()

        mean_loss = total_loss / max(num_steps, 1)
        epoch_losses.append(mean_loss)
        print(f"Epoch {epoch + 1}/{epochs} - loss: {mean_loss:.4f}")

    return epoch_losses


def load_finetuned_encoder(adapter_dir, base_model_name="bert-base-uncased", cache_dir=None):
    """Load the LoRA adapter back through the MLM model, then return its encoder."""
    base_model = BertForMaskedLM.from_pretrained(base_model_name, cache_dir=cache_dir)
    finetuned_model = PeftModel.from_pretrained(base_model, adapter_dir)
    return finetuned_model.base_model.model.bert


def run_finetuning(config_path=DEFAULT_CONFIG_PATH):
    """Run one LoRA fine-tuning experiment from a yaml config."""
    config = load_config(config_path)

    seed = config["experiment"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    output_config = config["output"]
    for key in ("output_root", "adapter_dir", "logs_dir", "cache_dir"):
        if not os.path.isabs(output_config[key]):
            output_config[key] = os.path.join(REPO_ROOT, output_config[key])

    os.makedirs(output_config["output_root"], exist_ok=True)
    os.makedirs(output_config["adapter_dir"], exist_ok=True)
    os.makedirs(output_config["logs_dir"], exist_ok=True)
    os.makedirs(output_config["cache_dir"], exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_model_name = config["model"]["base_model_name"]
    cache_dir = output_config["cache_dir"]

    tokenizer = BertTokenizerFast.from_pretrained(base_model_name, cache_dir=cache_dir)
    raw_data = load_raw_text_data(config["data"]["raw_text_path"])
    story_texts = build_story_texts(
        raw_data,
        filter_empty_tokens=config["data"]["filter_empty_tokens"],
    )
    dataloader = build_mlm_dataloader(
        story_texts,
        tokenizer,
        batch_size=config["training"]["batch_size"],
        max_length=config["data"]["max_length"],
        stride=config["data"]["stride"],
        min_chunk_length=config["data"]["min_chunk_length"],
        mlm_probability=config["training"]["mlm_probability"],
    )

    model = BertForMaskedLM.from_pretrained(base_model_name, cache_dir=cache_dir)
    lora_config = LoraConfig(
        r=config["lora"]["r"],
        lora_alpha=config["lora"]["lora_alpha"],
        lora_dropout=config["lora"]["lora_dropout"],
        target_modules=config["lora"]["target_modules"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    losses = train_bert(
        model,
        dataloader,
        epochs=config["training"]["epochs"],
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
        gradient_accumulation_steps=config["training"]["gradient_accumulation_steps"],
        max_grad_norm=config["training"]["max_grad_norm"],
        device=device,
    )

    # Saving the adapter is enough to reconstruct the fine-tuned model later.
    model.save_pretrained(output_config["adapter_dir"])
    if config["huggingface"]["save_tokenizer"]:
        tokenizer.save_pretrained(output_config["adapter_dir"])

    log_path = os.path.join(output_config["logs_dir"], "train_losses.json")
    with open(log_path, "w", encoding="utf-8") as file:
        json.dump({"epoch_losses": losses}, file, indent=2)

    if config["huggingface"]["push_to_hub"]:
        repo_id = config["huggingface"]["repo_id"]
        model.push_to_hub(repo_id, private=config["huggingface"]["private"])
        if config["huggingface"]["save_tokenizer"]:
            tokenizer.push_to_hub(repo_id, private=config["huggingface"]["private"])

    return {
        "adapter_dir": output_config["adapter_dir"],
        "losses": losses,
    }


if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CONFIG_PATH
    run_finetuning(config_path)
