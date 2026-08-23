"""
Shared utilities for SHAP/LIME interpretation jobs.
"""
from __future__ import annotations

from email.policy import default
import json
import os
import pickle
import random
import sys
from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import BertTokenizerFast, AutoTokenizer, AutoModel


def add_code_dir(code_dir: Optional[str]) -> None:
    if code_dir is None:
        return
    code_dir = str(Path(code_dir).resolve())
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)


def load_pickle(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


def save_pickle(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def choose_story(model_data: dict, story: Optional[str] = None, story_index: int = 0, seed: int = 42) -> str:
    '''
    Choose a story to interpret, based on user input and available stories in model_data.
    '''
    test_stories = list(model_data["test_stories"])
    if story is not None:
        if story not in test_stories:
            raise ValueError(f"Story {story!r} is not in model_data['test_stories'].")
        return story
    if story_index == -1:
        rng = random.Random(seed)
        return rng.choice(test_stories)
    return test_stories[story_index]


def choose_voxel(model_data: dict, voxel_index: Optional[int] = None, voxel_rank: int = 0) -> int:
    '''
    Choose a voxel to interpret, based on user input and available voxels in model_data.
    '''
    if voxel_index is not None:
        return int(voxel_index)
    cc = np.asarray(model_data["test_cc_all"]).ravel()
    order = np.argsort(cc)[::-1]  # highest CC first
    return int(order[voxel_rank])


def load_tokenizer_and_encoder(
    base_model_name: str = "bert-base-uncased",
    adapter_dir: Optional[str] = None,
    cache_dir: Optional[str] = None,
    device: str = "cuda",
):
    """
    Load either base BERT encoder or your LoRA fine-tuned encoder.

    If adapter_dir is supplied, this uses fine_tune_bert.load_finetuned_encoder(),
    which matches your training code: it loads BertForMaskedLM + LoRA adapter,
    then returns the BERT encoder.
    """
    if adapter_dir is not None:
        from fine_tune_bert import load_finetuned_encoder
        tokenizer_path = adapter_dir if os.path.exists(os.path.join(adapter_dir, "tokenizer.json")) else base_model_name
        tokenizer = BertTokenizerFast.from_pretrained(tokenizer_path, cache_dir=cache_dir)
        bert_model = load_finetuned_encoder(
            adapter_dir=adapter_dir,
            base_model_name=base_model_name,
            cache_dir=cache_dir,
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(base_model_name, cache_dir=cache_dir)
        bert_model = AutoModel.from_pretrained(base_model_name, cache_dir=cache_dir)

    bert_model.to(device)
    bert_model.eval()
    return tokenizer, bert_model


def build_predictor(
    model_data: dict,
    raw_data: dict,
    story: str,
    voxel_index: int,
    tokenizer,
    bert_model,
    max_length,
    stride,
    device: str = "cuda",
    preserve_timing: bool = True,
    trim: Tuple[int, int] = (10, -5),
    delays: Sequence[int] = (1, 2, 3, 4),
):
    from data import get_story_data
    from fmri_predictor_wrapper import StoryTiming, fMRI_Predictor

    story_info = get_story_data(raw_data, story, filter_empty_tokens=False)
    timing = StoryTiming(
        original_words=story_info["words"],
        data_times=story_info["data_times"],
        tr_times=story_info["tr_times"],
    )
    predictor = fMRI_Predictor(
        model_data=model_data,
        tokenizer=tokenizer,
        bert_model=bert_model,
        max_length=max_length,
        stride=stride,
        voxel_index=voxel_index,
        story_timing=timing,
        device=device,
        preserve_timing=preserve_timing,
        trim=trim,
        delays=delays,
        verbose=True,
    )
    return predictor, story_info


def make_text_input(words: Sequence[str], start_word: int = 0, n_words:None = None) -> str:
    '''
    Convert a slice of the story's words into a single string input for the predictor.
    By default, it takes all words from start_word to the end. You can specify n_words to take a specific number of words.
    '''

    if n_words is None:
        n_words = len(words) - start_word
    chunk = [str(w) for w in words[start_word:start_word + n_words] if str(w).strip() != ""]
    return " ".join(chunk)


def make_window_regression_predict_fn(
    predictor,
    window_start: Optional[int] = None,
    window_end: Optional[int] = None,
) -> Callable[[Sequence[str]], np.ndarray]:
    """
    Return a function text(s) -> scalar response.
    If no window is supplied, it uses predictor.predict, usually whole-timecourse mean.
    If a window is supplied, it uses mean predicted response over TR [window_start:window_end].
    """
    if window_start is None and window_end is None:
        return predictor.predict

    def predict_window(texts):
        if isinstance(texts, str):
            texts = [texts]
        out = []
        for text in texts:
            tc = predictor.predict_timecourse(str(text))
            s = 0 if window_start is None else int(window_start)
            e = len(tc) if window_end is None else int(window_end)
            out.append(float(np.mean(tc[s:e])) if e > s else 0.0)
        return np.asarray(out, dtype=np.float32)

    return predict_window


def make_lime_probability_style_fn(regression_predict_fn: Callable[[Sequence[str]], np.ndarray]):
    """
    Older LimeTextExplainer versions only support classification-style outputs.
    We rescale the regression prediction within each perturbation batch and use it
    as a pseudo high-response score. This is not a true probability.
    """
    def lime_predict(texts):
        preds = np.asarray(regression_predict_fn(texts), dtype=float).ravel()
        scaled = (preds - preds.min()) / (preds.max() - preds.min() + 1e-8)
        return np.column_stack([1.0 - scaled, scaled]).astype(np.float32)
    return lime_predict


def write_json(obj: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
