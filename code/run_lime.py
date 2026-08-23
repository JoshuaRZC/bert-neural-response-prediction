"""Run LIME word-importance for one story/window/voxel and save results."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

DEFAULT_LIME_CONFIG_PATH = "configs/lime/config_lime_sub2_vol0_story0.yaml"


def _normalize_optional_int(value):
    """Convert null-like YAML values to None and numeric strings to int."""
    if value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"", "none", "null", "~"}:
            return None
        return int(v)
    return int(value)


def parse_args(config_defaults=None):
    if config_defaults is None:
        config_defaults = {}

    p = argparse.ArgumentParser()
    p.add_argument("--code-dir", default=".", help="Folder containing data.py, fine_tune_bert.py, fmri_predictor_wrapper.py")
    p.add_argument("--config", default=DEFAULT_LIME_CONFIG_PATH, help="Path to YAML LIME interpretation config (inherits model settings from referenced lora_config)")
    p.add_argument("--model-pkl", default=config_defaults.get("model_pkl"), help="Ridge model pickle file")
    p.add_argument("--raw-text-pkl", default=config_defaults.get("raw_text_pkl"), help="Raw text pickle file")
    p.add_argument("--adapter-dir", default=config_defaults.get("adapter_dir"), help="LoRA adapter folder; omit for base BERT")
    p.add_argument("--base-model-name", default=config_defaults.get("base_model_name", "bert-base-uncased"))
    p.add_argument("--cache-dir", default=config_defaults.get("cache_dir"))
    p.add_argument("--out-dir", default=config_defaults.get("output_dir"), help="Output directory for LIME results")
    p.add_argument("--story", default=None)
    p.add_argument("--story-index", type=int, default=config_defaults.get("story_index", 0), help="Use -1 for random test story")
    p.add_argument("--seed", type=int, default=config_defaults.get("seed", 42))
    p.add_argument("--voxel-index", type=int, default=config_defaults.get("voxel_index"))
    p.add_argument("--voxel-rank", type=int, default=config_defaults.get("voxel_rank", 0), help="0 = highest test CC voxel")
    p.add_argument("--start-word", type=int, default=config_defaults.get("start_word", 0))
    n_words_default = _normalize_optional_int(config_defaults.get("n_words", None))
    p.add_argument("--n-words", type=int, default=n_words_default, help="Number of words to include in the input text slice for LIME interpretation; default is None, which means include all words from start-word to the end of the story")
    p.add_argument("--window-start", type=int, default=config_defaults.get("window_start"))
    p.add_argument("--window-end", type=int, default=config_defaults.get("window_end"))
    p.add_argument("--num-features", type=int, default=config_defaults.get("num_features", 10))
    p.add_argument("--num-samples", type=int, default=config_defaults.get("num_samples", 100))
    p.add_argument("--preserve-timing", default=config_defaults.get("preserve_timing", True), action="store_true")
    p.add_argument("--max-length", type=int, default=config_defaults.get("max_length"), help="Max sequence length; default None = inherit from lora_config")
    p.add_argument("--stride", type=int, default=config_defaults.get("stride"), help="Stride for windowed evaluation; default None = inherit from lora_config")
    p.add_argument("--device", default=config_defaults.get("device", "cuda"))
    return p.parse_args()


def load_configs_and_defaults(code_dir: str = ".", lime_config_path: str = DEFAULT_LIME_CONFIG_PATH) -> dict:
    """
    Load LIME and LoRA configs, extract defaults for argument parsing.
    Returns dict of config_defaults to pass to parse_args().
    """
    from fine_tune_bert import load_config
    
    config_defaults = {}

    if os.path.exists(lime_config_path):
        lime_config = load_config(lime_config_path)
        lora_config_path = lime_config.get("lora_config", "configs/config_bert_lora_exp023.yaml")

        # Make lora_config_path absolute if needed
        if not os.path.isabs(lora_config_path):
            lora_config_path = os.path.join(os.path.dirname(lime_config_path), lora_config_path)

        # Extract defaults from LIME config
        config_defaults.update({
            "model_pkl": lime_config.get("model_pkl"),
            "raw_text_pkl": lime_config.get("raw_text_pkl"),
            "output_dir": lime_config.get("output_dir"),
            "story_index": lime_config.get("story", {}).get("index", 0) if isinstance(lime_config.get("story"), dict) else 0,
            "seed": lime_config.get("seed", 42),
            "voxel_index": lime_config.get("voxel", {}).get("index") if isinstance(lime_config.get("voxel"), dict) else None,
            "voxel_rank": lime_config.get("voxel", {}).get("rank", 0) if isinstance(lime_config.get("voxel"), dict) else 0,
            "start_word": lime_config.get("text_selection", {}).get("start_word", 0) if isinstance(lime_config.get("text_selection"), dict) else 0,
            "n_words": lime_config.get("text_selection", {}).get("n_words", None) if isinstance(lime_config.get("text_selection"), dict) else None,
            "window_start": lime_config.get("prediction_window", {}).get("start") if isinstance(lime_config.get("prediction_window"), dict) else None,
            "window_end": lime_config.get("prediction_window", {}).get("end") if isinstance(lime_config.get("prediction_window"), dict) else None,
            "num_features": lime_config.get("lime", {}).get("num_features", 10) if isinstance(lime_config.get("lime"), dict) else 10,
            "num_samples": lime_config.get("lime", {}).get("num_samples", 100) if isinstance(lime_config.get("lime"), dict) else 100,
            "device": lime_config.get("device", "cuda"),
            "preserve_timing": lime_config.get("model", {}).get("preserve_timing", True) if isinstance(lime_config.get("model"), dict) else True,
        })

        # Extract model settings from LIME config (or will inherit from LoRA config)
        if isinstance(lime_config.get("model"), dict):
            if lime_config["model"].get("max_length") is not None:
                config_defaults["max_length"] = lime_config["model"]["max_length"]
            if lime_config["model"].get("stride") is not None:
                config_defaults["stride"] = lime_config["model"]["stride"]

        # Load LoRA config to get adapter_dir, base_model_name, cache_dir, max_length (if not overridden), stride (if not overridden)
        if os.path.exists(lora_config_path):
            lora_config = load_config(lora_config_path)
            config_defaults.update({
                "adapter_dir": lora_config.get("output", {}).get("adapter_dir"),
                "base_model_name": lora_config.get("model", {}).get("base_model_name", "bert-base-uncased"),
                "cache_dir": lora_config.get("output", {}).get("cache_dir"),
            })

            # Use LoRA config max_length/stride if not overridden in LIME config
            if config_defaults.get("max_length") is None:
                config_defaults["max_length"] = lora_config.get("data", {}).get("max_length")
            if config_defaults.get("stride") is None:
                config_defaults["stride"] = lora_config.get("data", {}).get("stride")
    
    return config_defaults


def run_lime(args) -> None:
    """
    Core LIME interpretation workflow.
    
    Takes parsed arguments and runs the full pipeline:
    - Load model and data
    - Select story and voxel
    - Load tokenizer and BERT
    - Build predictor
    - Run LIME
    - Save results
    """
    from fmri_interpretation_common import (
        build_predictor, choose_story, choose_voxel, load_pickle,
        load_tokenizer_and_encoder, make_lime_probability_style_fn,
        make_text_input, make_window_regression_predict_fn, save_pickle, write_json,
    )
    from lime.lime_text import LimeTextExplainer

    device = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    sys.path.insert(0, str(Path(args.code_dir).resolve()))

    os.makedirs(args.out_dir, exist_ok=True)

    # Resolve relative paths (adapter_dir, model_pkl, raw_text_pkl) against the repo root
    code_root = Path(args.code_dir).resolve()
    repo_root = code_root.parent
    if args.adapter_dir:
        adapter_path = Path(args.adapter_dir)
        if not adapter_path.is_absolute():
            cand = repo_root / args.adapter_dir
            if cand.exists():
                args.adapter_dir = str(cand)
            else:
                cand2 = code_root / args.adapter_dir
                if cand2.exists():
                    args.adapter_dir = str(cand2)
    
    # Resolve model and raw text pickle paths similarly
    if args.model_pkl and not os.path.isabs(args.model_pkl):
        cand = repo_root / args.model_pkl
        if cand.exists():
            args.model_pkl = str(cand)
    if args.raw_text_pkl and not os.path.isabs(args.raw_text_pkl):
        cand = repo_root / args.raw_text_pkl
        if cand.exists():
            args.raw_text_pkl = str(cand)
    
    # Resolve cache path consistently with training/embedding scripts.
    if args.cache_dir and not os.path.isabs(args.cache_dir):
        args.cache_dir = str(repo_root / args.cache_dir)

    # Load ridge regressor and text data, select story and voxel to interpret
    print("Loading model and data, selecting story and voxel...")
    model_data = load_pickle(args.model_pkl)
    raw_data = load_pickle(args.raw_text_pkl)
    story = choose_story(model_data, args.story, args.story_index, args.seed)
    voxel = choose_voxel(model_data, args.voxel_index, args.voxel_rank)

    # Load tokenizer and BERT
    print("Loading tokenizer and BERT model...")
    tokenizer, bert_model = load_tokenizer_and_encoder(
        base_model_name=args.base_model_name,
        adapter_dir=args.adapter_dir,
        cache_dir=args.cache_dir,
        device=device,
    )

    # Build predictor and text input
    print("Building predictor and preparing text input...")
    predictor, story_info = build_predictor(
        model_data,
        raw_data,
        story,
        voxel,
        tokenizer,
        bert_model,
        max_length=args.max_length,
        stride=args.stride,
        device=device,
        preserve_timing=args.preserve_timing,
    )
    text_input = make_text_input(story_info["words"], args.start_word, args.n_words)
    reg_predict = make_window_regression_predict_fn(predictor, args.window_start, args.window_end)
    lime_predict = make_lime_probability_style_fn(reg_predict)

    pred_original = float(reg_predict([text_input])[0])

    # Run LIME and save outputs
    print("Running LIME interpretation...")
    explainer = LimeTextExplainer(class_names=["low_response", "high_response"])
    exp = explainer.explain_instance(
        text_instance=text_input,
        classifier_fn=lime_predict,
        labels=[1],
        num_features=args.num_features,
        num_samples=args.num_samples,
    )

    end_word = args.start_word + args.n_words if args.n_words is not None else "end"
    base = f"lime_{story}_voxel{voxel}_words{args.start_word}-{end_word}"
    if args.window_start is not None or args.window_end is not None:
        base += f"_tr{args.window_start}-{args.window_end}"

    save_pickle(exp, os.path.join(args.out_dir, base + ".pkl"))
    exp.save_to_file(os.path.join(args.out_dir, base + ".html"), labels=[1])

    # Process LIME results to get top words and save as CSV, along with metadata JSON
    rows = exp.as_list(label=1)
    df = pd.DataFrame(rows, columns=["word", "lime_weight"])
    df["abs_lime_weight"] = df["lime_weight"].abs()
    df.to_csv(os.path.join(args.out_dir, base + "_top_words.csv"), index=False)

    write_json({
        "method": "LIME",
        "story": story,
        "voxel": voxel,
        "voxel_rank": args.voxel_rank,
        "text_start_word": args.start_word,
        "n_words": args.n_words,
        "window_start": args.window_start,
        "window_end": args.window_end,
        "num_features": args.num_features,
        "num_samples": args.num_samples,
        "pred_original": pred_original,
        "top_words": [w for w, _ in rows],
        "output_base": base,
    }, os.path.join(args.out_dir, base + "_metadata.json"))

    print(f"Saved LIME outputs to {args.out_dir}/{base}*")


def main():
    """
    Main entry point: handle config loading and dispatch to run_lime().
    """
    sys.path.insert(0, str(Path(os.getcwd()).resolve()))
    
    # Parse only the config and code-dir flags to locate config files
    print("Parsing arguments and loading configs...")
    partial = argparse.ArgumentParser(add_help=False)
    partial.add_argument("--code-dir", default=".")
    partial.add_argument("--config", default=DEFAULT_LIME_CONFIG_PATH)
    args_partial, _ = partial.parse_known_args()
    code_dir = getattr(args_partial, "code_dir", ".")
    lime_config_path = getattr(args_partial, "config", DEFAULT_LIME_CONFIG_PATH)

    # Load configs and extract defaults
    config_defaults = load_configs_and_defaults(code_dir, lime_config_path)
    
    # Parse all args with config defaults
    args = parse_args(config_defaults)
    args.code_dir = code_dir
    
    # Run the core LIME workflow
    run_lime(args)


if __name__ == "__main__":
    main()
