"""
This wrapper is designed for the model_data object saved by run_ridge_pipeline.py:
    model_data = {
        "x_mu": ..., "x_sd": ...,
        "blocks": [{"voxel_start": ..., "voxel_end": ..., "weights": ...}, ...]
    }

It converts perturbed text from LIME/SHAP into the same feature space used during
ridge training:
    text -> BERT/LoRA word embeddings -> Lanczos downsample -> trim -> delays -> z-score -> ridge weights

Important for interpretation:
    For LIME/SHAP perturbations, the best default is preserve_timing=True.
    This aligns perturbed words back onto the original story word positions and fills
    removed words with zeros, so the downsampled design matrix keeps the original
    fMRI timing.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from typing import  List, Optional, Sequence, Tuple, Union
from data import extract_word_embeddings_from_model

import numpy as np


try:
    # If running inside your project repo where ridge_utils is installed/importable.
    from ridge_utils.interpdata import lanczosinterp2D
    from ridge_utils.utils import make_delayed
except Exception:
    # If running from the same folder as the uploaded helper files.
    from interpdata import lanczosinterp2D
    from utils import make_delayed


ArrayLike = Union[np.ndarray, Sequence[float]]


@dataclass
class StoryTiming:
    """
    Timing information needed to reproduce the training preprocessing.

    original_words:
        Original story words in the same order used to create the original BERT embeddings.
    data_times:
        Word-level timing. Length should equal len(original_words).
    tr_times:
        Target TR times used for Lanczos downsampling.

    You can usually get these from your raw_data[story] DataSequence:
        timing = StoryTiming.from_datasequence(raw_data[story])
    """

    original_words: List[str]
    data_times: np.ndarray
    tr_times: np.ndarray

    @classmethod
    def from_datasequence(cls, ds) -> "StoryTiming":
        return cls(
            original_words=[str(w) for w in ds.data],
            data_times=np.asarray(ds.data_times, dtype=np.float64),
            tr_times=np.asarray(ds.tr_times, dtype=np.float64),
        )


class fMRI_Predictor:
    """
    Wrapper around the saved block-wise ridge model for one voxel.

    Parameters
    ----------
    model_data : dict
        The pickle object saved by evaluate_test_storywise() in run_ridge_pipeline.py.
    tokenizer : transformers tokenizer
        Usually BertTokenizerFast.
    bert_model : torch.nn.Module
        Pretrained or LoRA fine-tuned BERT encoder.
    voxel_index : int
        Global voxel index to interpret.
    story_timing : StoryTiming or None
        Recommended for LIME/SHAP on a known test story. Preserves original timing.
    device : str
        "cpu" or "cuda".
    delays : sequence[int]
        Must match training; your project uses [1, 2, 3, 4].
    trim : tuple[int, int]
        Row trimming after downsampling. Your pipeline likely uses (10, -5).
        Set to (0, None) if you already pass pre-trimmed tr_times or do not trim.
    lanczos_window : int
        Window for Lanczos interpolation; default is 3.
    preserve_timing : bool
        If True, align perturbed text back to original story positions and zero out
        missing words. This is the recommended setting for LIME/SHAP.
    reduce : str
        How to convert a predicted timecourse into one scalar for LIME/SHAP.
        Options: "mean", "sum", "max", "last".
    """

    def __init__(
        self,
        model_data: dict,
        tokenizer,
        bert_model,
        voxel_index: int,
        story_timing: Optional[StoryTiming] = None,
        device: str = "cpu",
        delays: Sequence[int] = (1, 2, 3, 4),
        trim: Tuple[int, Optional[int]] = (10, -5),
        lanczos_window: int = 3,
        preserve_timing: bool = True,
        reduce: str = "mean",
        verbose: bool = True,
        max_length: int = 512,
        stride: int = 256,
    ):
        self.model_data = model_data
        self.tokenizer = tokenizer
        self.bert_model = bert_model.to(device)
        self.bert_model.eval()
        self.voxel_index = int(voxel_index)
        self.story_timing = story_timing
        self.device = device
        self.delays = list(delays)
        self.trim = trim
        self.lanczos_window = int(lanczos_window)
        self.preserve_timing = bool(preserve_timing)
        self.reduce = reduce
        self.verbose = verbose
        self.max_length = int(max_length)
        self.stride = int(stride)

        self.x_mu = np.asarray(model_data["x_mu"], dtype=np.float32)
        self.x_sd = np.asarray(model_data["x_sd"], dtype=np.float32)
        self.x_sd = np.where(np.abs(self.x_sd) < 1e-8, 1.0, self.x_sd)
        self.n_features = int(model_data.get("n_features", self.x_mu.shape[1]))

        self._find_voxel_block()

    @classmethod
    def from_pickle(
        cls,
        model_pkl_path: str,
        tokenizer,
        bert_model,
        voxel_index: int,
        **kwargs,
    ) -> "fMRI_Predictor":
        with open(model_pkl_path, "rb") as f:
            model_data = pickle.load(f)
        return cls(model_data, tokenizer, bert_model, voxel_index, **kwargs)

    def _find_voxel_block(self) -> None:
        for block in self.model_data["blocks"]:
            start = int(block["voxel_start"])
            end = int(block["voxel_end"])
            if start <= self.voxel_index < end:
                self.block_start = start
                self.block_end = end
                self.local_voxel_index = self.voxel_index - start
                self.weights = np.asarray(block["weights"], dtype=np.float32)

                if self.verbose:
                    print(
                        f"Found voxel {self.voxel_index} in block "
                        f"[{self.block_start}, {self.block_end}); "
                        f"local index = {self.local_voxel_index}; "
                        f"weights shape = {self.weights.shape}"
                    )
                return

        raise ValueError(f"Voxel {self.voxel_index} not found in model_data['blocks'].")

    @staticmethod
    def _normalize_word(w: str) -> str:
        return str(w).lower().strip()

    def _embed_words(
        self,
        words: Sequence[str]
    ) -> np.ndarray:
        """Return word-level BERT embeddings, shape (n_words, hidden_size)."""
        return extract_word_embeddings_from_model(
            words = words,
            tokenizer = self.tokenizer,
            model = self.bert_model,
            device = self.device,
            max_length = self.max_length,
            stride = self.stride,

        ).astype(np.float32)


    def _align_perturbed_embeddings_to_original_timing(
        self,
        perturbed_words: Sequence[str],
        perturbed_embeddings: np.ndarray,
    ) -> np.ndarray:
        """
        Greedily align LIME/SHAP perturbed words back to original word positions.

        This assumes the perturbed text preserves word order, which is true for common
        text perturbation explainers. Removed words become all-zero rows.
        """
        if self.story_timing is None:
            raise ValueError("story_timing is required when preserve_timing=True.")

        original_words = [self._normalize_word(w) for w in self.story_timing.original_words]
        perturbed_words_norm = [self._normalize_word(w) for w in perturbed_words]

        hidden_size = perturbed_embeddings.shape[1]
        aligned = np.zeros((len(original_words), hidden_size), dtype=np.float32)

        search_start = 0
        for j, word in enumerate(perturbed_words_norm):
            matched_idx = None
            for i in range(search_start, len(original_words)):
                if original_words[i] == word:
                    matched_idx = i
                    break
            if matched_idx is not None:
                aligned[matched_idx] = perturbed_embeddings[j]
                search_start = matched_idx + 1
            # If no match is found, ignore the word. This is safer than changing timing.

        return aligned

    def _make_fallback_times(self, n_words: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Approximate timing for arbitrary text when no story_timing is supplied.
        This is only a fallback. For report-quality LIME/SHAP, pass StoryTiming.
        """
        if n_words == 0:
            return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

        # Approximate 2 words/sec and TR every 2 sec.
        duration = max(n_words / 2.0, 2.0)
        data_times = np.linspace(0.0, duration, n_words, endpoint=False)
        tr_times = np.arange(0.0, duration, 2.0)
        return data_times, tr_times

    def _downsample_trim_delay(self, word_embeddings: np.ndarray) -> np.ndarray:
        """Apply Lanczos downsampling, trimming, and delays."""
        if word_embeddings.shape[0] == 0:
            return np.zeros((0, self.n_features), dtype=np.float32)

        if self.story_timing is not None:
            data_times = np.asarray(self.story_timing.data_times, dtype=np.float64)
            tr_times = np.asarray(self.story_timing.tr_times, dtype=np.float64)
        else:
            data_times, tr_times = self._make_fallback_times(word_embeddings.shape[0])

        if len(data_times) != word_embeddings.shape[0]:
            raise ValueError(
                f"Timing mismatch: len(data_times)={len(data_times)} but "
                f"word_embeddings has {word_embeddings.shape[0]} rows. "
                "For LIME/SHAP, use preserve_timing=True with StoryTiming."
            )

        X = lanczosinterp2D(
            word_embeddings.astype(np.float32),
            oldtime=data_times,
            newtime=tr_times,
            window=self.lanczos_window,
        ).astype(np.float32)

        trim_start, trim_end = self.trim
        trim_start = 0 if trim_start is None else int(trim_start)
        if trim_end is None:
            X = X[trim_start:]
        else:
            X = X[trim_start:int(trim_end)]

        X = make_delayed(X, self.delays).astype(np.float32)
        return X

    def text_to_design_matrix(self, text: str) -> np.ndarray:
        """
        Convert one raw/perturbed text string to the final ridge design matrix X.
        """
        words = text.split()
        hidden_size = int(self.bert_model.config.hidden_size)

        if len(words) == 0:
            if self.story_timing is None:
                return np.zeros((0, self.n_features), dtype=np.float32)
            zero_word_embeddings = np.zeros(
                (len(self.story_timing.original_words), hidden_size),
                dtype=np.float32,
            )
            return self._downsample_trim_delay(zero_word_embeddings)

        emb = self._embed_words(words)

        if self.preserve_timing and self.story_timing is not None:
            emb = self._align_perturbed_embeddings_to_original_timing(words, emb)

        X = self._downsample_trim_delay(emb)

        if X.shape[1] != self.n_features:
            raise ValueError(
                f"Feature dimension mismatch: created X with {X.shape[1]} columns, "
                f"but saved ridge model expects {self.n_features}. "
                f"Check BERT hidden size, delays={self.delays}, and trim={self.trim}."
            )

        return X.astype(np.float32)

    def predict_timecourse(self, text: str) -> np.ndarray:
        """Predict this voxel's fMRI response timecourse for one text."""
        X = self.text_to_design_matrix(text)
        if X.shape[0] == 0:
            return np.zeros((0,), dtype=np.float32)

        X_z = (X - self.x_mu) / self.x_sd
        w = self.weights[:, self.local_voxel_index]
        pred = X_z @ w
        return np.asarray(pred, dtype=np.float32)

    def _reduce_timecourse(self, pred: np.ndarray) -> float:
        if pred.size == 0:
            return 0.0
        if self.reduce == "mean":
            return float(np.mean(pred))
        if self.reduce == "sum":
            return float(np.sum(pred))
        if self.reduce == "max":
            return float(np.max(pred))
        if self.reduce == "last":
            return float(pred[-1])
        raise ValueError("reduce must be one of: 'mean', 'sum', 'max', 'last'.")

    def predict(self, texts: Union[str, Sequence[str]]) -> np.ndarray:
        """
        LIME/SHAP-compatible prediction function.

        Input
        -----
        texts : str or list[str]
            Perturbed versions of the same story/text.

        Output
        ------
        np.ndarray, shape (n_texts,)
            One scalar prediction per text.
        """
        if isinstance(texts, str):
            texts = [texts]

        preds = []
        for text in texts:
            pred_tc = self.predict_timecourse(str(text))
            preds.append(self._reduce_timecourse(pred_tc))

        return np.asarray(preds, dtype=np.float32)


    def predict_for_lime(self, texts):
        """
        LIME-compatible prediction function.
        This is the same as predict(), but returns a 2D array with columns for class 0 and class 1 probabilities, which LIME expects for regression tasks. The "probabilities" are derived from the raw predictions by min-max scaling to [0, 1], where class 1 corresponds to higher predicted fMRI response. The class 1 stands for pesudo "high response" and class 0 for "low response". This allows LIME to treat the regression output as a binary classification for explanation purposes.
        Returns shape (n_samples, 2)
        with columns [fMRI_predicted_class0, fMRI_predicted_class1].
        """
        preds = self.predict(texts).astype(float)

        preds_scaled = (preds - preds.min()) / (preds.max() - preds.min() + 1e-8)

        return np.column_stack([1 - preds_scaled, preds_scaled])