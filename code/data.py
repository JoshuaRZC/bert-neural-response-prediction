import os
import pickle
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import DataCollatorForLanguageModeling


DEFAULT_RAW_TEXT_PATH = "/ocean/projects/mth250011p/shared/215a/final_project/data/raw_text.pkl"
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def load_raw_text_data(raw_text_path=None):
    """Load the story dictionary from raw_text.pkl."""
    if raw_text_path is None:
        raw_text_path = DEFAULT_RAW_TEXT_PATH

    with open(raw_text_path, "rb") as file:
        return pickle.load(file)


def list_story_names(raw_data):
    """Return the story names in the original order."""
    return list(raw_data.keys())


def get_story_data(raw_data, story, filter_empty_tokens=False):
    """Return the words and timing arrays for one story."""
    seq = raw_data[story]
    words = ["" if word is None else str(word) for word in seq.data]
    data_times = np.asarray(seq.data_times)

    if filter_empty_tokens:
        keep = np.array([word.strip() != "" for word in words], dtype=bool)
        words = [word for word, use_word in zip(words, keep) if use_word]
        data_times = data_times[keep]

    return {
        "words": words,
        "data_times": data_times,
        "tr_times": np.asarray(seq.tr_times),
    }


def build_story_texts(raw_data, stories=None, filter_empty_tokens=True):
    """Join each story into one text string for MLM fine-tuning."""
    if stories is None:
        stories = list_story_names(raw_data)

    story_texts = {}
    for story in stories:
        story_info = get_story_data(
            raw_data,
            story,
            filter_empty_tokens=filter_empty_tokens,
        )
        story_texts[story] = " ".join(story_info["words"])

    return story_texts


class TextDataset(Dataset):
    """Dataset of overlapping token chunks for masked LM training."""

    def __init__(self, texts, tokenizer, max_length=512, stride=256, min_chunk_length=32):
        self.examples = []

        special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
        content_length = max_length - special_tokens
        cls_token_id = tokenizer.cls_token_id
        sep_token_id = tokenizer.sep_token_id

        for text in texts:
            # Tokenize first, then convert to ids. This avoids pushing the whole story
            # through the model-length checks before we split it into windows.
            tokens = tokenizer.tokenize(text)
            token_ids = tokenizer.convert_tokens_to_ids(tokens)

            # Long stories do not fit in one BERT pass, so we slide a window over them.
            for start in range(0, len(token_ids), stride):
                chunk = token_ids[start:start + content_length]
                if len(chunk) < min_chunk_length:
                    continue

                chunk = [cls_token_id] + chunk + [sep_token_id]
                self.examples.append(torch.tensor(chunk, dtype=torch.long))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return {"input_ids": self.examples[idx]}


def build_mlm_dataloader(
    story_texts,
    tokenizer,
    batch_size=8,
    max_length=512,
    stride=256,
    min_chunk_length=32,
    mlm_probability=0.15,
    shuffle=True,
):
    """Build the dataloader for BERT MLM fine-tuning."""
    texts = list(story_texts.values()) if isinstance(story_texts, dict) else list(story_texts)
    dataset = TextDataset(
        texts,
        tokenizer,
        max_length=max_length,
        stride=stride,
        min_chunk_length=min_chunk_length,
    )
    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=mlm_probability,
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collator)


def extract_word_embeddings_from_model(
    words,
    tokenizer,
    model,
    device=None,
    max_length=512,
    stride=256,
):
    """Extract one embedding per original word from a BERT-style encoder."""
    if device is None:
        device = next(model.parameters()).device
    else:
        device = torch.device(device)

    hidden_size = model.config.hidden_size
    if not words:
        return np.zeros((0, hidden_size), dtype=np.float32)

    encoded = tokenizer(
        words,
        is_split_into_words=True,
        return_attention_mask=True,
        return_overflowing_tokens=True,
        truncation=True,
        max_length=max_length,
        stride=stride,
        padding=False,
    )

    word_sums = np.zeros((len(words), hidden_size), dtype=np.float32)
    word_counts = np.zeros(len(words), dtype=np.int32)

    model.eval()
    with torch.inference_mode():
        # A word can appear in more than one overlapping window, so we average across windows too.
        for batch_index in range(len(encoded["input_ids"])):
            input_ids = torch.tensor(encoded["input_ids"][batch_index], dtype=torch.long)
            attention_mask = torch.tensor(encoded["attention_mask"][batch_index], dtype=torch.long)
            word_ids = encoded.word_ids(batch_index=batch_index)

            outputs = model(
                input_ids=input_ids.unsqueeze(0).to(device),
                attention_mask=attention_mask.unsqueeze(0).to(device),
            )
            hidden_states = outputs.last_hidden_state[0].detach().cpu()

            grouped_tokens = {}
            for token_idx, word_id in enumerate(word_ids):
                if word_id is None:
                    continue
                grouped_tokens.setdefault(word_id, []).append(token_idx)

            for word_id, token_indices in grouped_tokens.items():
                word_sums[word_id] += hidden_states[token_indices].mean(dim=0).numpy()
                word_counts[word_id] += 1

    word_embeddings = np.zeros_like(word_sums)
    nonzero = word_counts > 0
    word_embeddings[nonzero] = word_sums[nonzero] / word_counts[nonzero, None]
    return word_embeddings


def extract_embeddings_for_stories(
    raw_data,
    stories,
    tokenizer,
    model,
    device=None,
    max_length=512,
    stride=256,
    filter_empty_tokens=False,
):
    """Extract one word-embedding matrix for each story."""
    embeddings = {}
    for story in stories:
        words = get_story_data(
            raw_data,
            story,
            filter_empty_tokens=filter_empty_tokens,
        )["words"]
        embeddings[story] = extract_word_embeddings_from_model(
            words,
            tokenizer,
            model,
            device=device,
            max_length=max_length,
            stride=stride,
        )

    return embeddings


def save_story_embeddings(embeddings, output_path):
    """Save the story embedding dictionary with pickle."""
    with open(output_path, "wb") as file:
        pickle.dump(embeddings, file)


def split_based_on_flags(data, stories, p, min_len, max_len):
    sentences = []
    for story in stories:
        words = data[story].data
        flags = np.full(len(words), False)
        pos = 0

        for i in range(len(words) - 1):
            # If the sentence exceeds max_len, cut the sentence
            if i - pos > max_len:
                flags[i] = True
                pos = i

            # If the pause between words is long and the current sentence exceeds min_len,
            # Cut the sentence
            elif np.diff(data[story].data_times)[i] >= p and i - pos > min_len:
                flags[i] = True
                pos = i

        current_sentence = []

        for word, flag in zip(words, flags):
            current_sentence.append(word)  # Add words to the current sentence
            if flag:
                sentences.append(current_sentence)  # Add current sentence to the list
                current_sentence = []  # Create new sentence

        if current_sentence: # Last sentence
            sentences.append(current_sentence)

            # Make sure that last sentence should have enough length
            while len(sentences[-1]) < min_len: 
                sentences[-2] = sentences[-2] + sentences[-1]
                sentences.pop()

    return sentences