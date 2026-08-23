import pickle
import numpy as np
from sklearn.model_selection import train_test_split
import preprocessing as ppc
from pathlib import Path
import sys
import os
from collections import Counter
import torch
from transformers import BertTokenizer, BertModel

# bridges version: 
TEXT_FILE_PATH = "/ocean/projects/mth250011p/shared/215a/final_project/data/raw_text.pkl"
SUBJECT2_DATA_PATH = "/ocean/projects/mth250011p/shared/215a/final_project/data/subject2/"
SUBJECT3_DATA_PATH = "/ocean/projects/mth250011p/shared/215a/final_project/data/subject3/"

# scf version:  
#TEXT_FILE_PATH = '/scratch/users/s214/lab3/raw_text.pkl'
#SUBJECT2_DATA_PATH = "/scratch/users/s214/lab3/subject2/"
#SUBJECT3_DATA_PATH = "/scratch/users/s214/lab3/subject3/"


def make_data(
    text_file_path=TEXT_FILE_PATH,
    subject2_data_path=SUBJECT2_DATA_PATH,
    subject3_data_path=SUBJECT3_DATA_PATH,
):
    '''
    Loads the raw text data and the subject data, and returns the raw data excluding the stories
    that are not in subject data, and the final story list.
    '''
    cwd = Path.cwd().resolve()
    for parent in [cwd, *cwd.parents]:
        if (parent / "ridge_utils").exists():
            sys.path.insert(0, str(parent))
            break
    with open(text_file_path, "rb") as file:
        rawdata = pickle.load(file)

    files_subject2 = os.listdir(subject2_data_path)
    story_list_subject2 = [f[:-4] for f in files_subject2 if f.endswith(".npy")]
    files_subject3 = os.listdir(subject3_data_path)
    story_list_subject3 = [f[:-4] for f in files_subject3 if f.endswith(".npy")]

    exluded_stories_subject2 = set(rawdata.keys()) - set(story_list_subject2)
    exluded_stories_subject3 = set(rawdata.keys()) - set(story_list_subject3)
    final_story_list = list(set(rawdata.keys()) - exluded_stories_subject2 - exluded_stories_subject3)

    print(f"Number of stories after exclusion: {len(final_story_list)}")

    rawdata = {story: rawdata[story] for story in final_story_list}
    return rawdata, final_story_list


def make_splits(story_list, test_size=0.3, random_state=1):
    '''
    Splits the story list into train and test sets.
    '''
    train_stories, test_stories = train_test_split(story_list, test_size=test_size, random_state=random_state)
    return train_stories, test_stories


def get_bert_model(model_name='bert-base-uncased'):
    '''
    Loads and returns the BERT tokenizer and model.
    '''
    tokenizer = BertTokenizer.from_pretrained(model_name)
    bert_model = BertModel.from_pretrained(model_name)
    bert_model.eval()
    return bert_model, tokenizer


def make_bert_embedding(data, story_list, bert_model, tokenizer, device='cpu', batch_size=64):
    '''
    Makes word-level BERT embeddings for each story using the last hidden state.
    Each word token gets a 768-dim contextual embedding from BERT.

    BERT processes the full story in chunks (up to 512 tokens). For each word
    in the original story, we extract its corresponding hidden state. Subword
    tokens are mean-pooled back to word level.

    Returns a dictionary of {story: embedding array of shape (num_words, 768)}.
    '''
    bert_model = bert_model.to(device)
    embed_dict = {}

    for story in story_list:
        words = data[story].__dict__["data"]
        story_embeddings = []

        # Process in chunks of up to 512 tokens (BERT max), with a stride to
        # avoid cutting words mid-context. We use a simple non-overlapping
        # sliding window here keyed on words, not subword tokens.
        i = 0
        while i < len(words):
            chunk_words = words[i: i + batch_size]
            chunk_text = " ".join(chunk_words)

            encoding = tokenizer(
                chunk_text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                return_offsets_mapping=False,
            )
            encoding = {k: v.to(device) for k, v in encoding.items()}

            with torch.no_grad():
                output = bert_model(**encoding)

            # hidden states: (1, seq_len, 768); strip [CLS] and [SEP]
            hidden = output.last_hidden_state[0, 1:-1, :]  # (seq_len - 2, 768)

            # Map subword tokens back to words via the tokenizer's word_ids
            word_ids = tokenizer(
                chunk_text,
                truncation=True,
                max_length=512,
            ).word_ids()[1:-1]  # strip CLS/SEP positions

            # Mean-pool subword embeddings per word
            num_words_in_chunk = len(chunk_words)
            word_vecs = np.zeros((num_words_in_chunk, hidden.shape[-1]))
            word_counts = np.zeros(num_words_in_chunk)

            for token_idx, word_idx in enumerate(word_ids):
                if word_idx is None or word_idx >= num_words_in_chunk:
                    continue
                word_vecs[word_idx] += hidden[token_idx].cpu().numpy()
                word_counts[word_idx] += 1

            # Avoid division by zero for any word that got no tokens
            word_counts = np.where(word_counts == 0, 1, word_counts)
            word_vecs /= word_counts[:, None]

            story_embeddings.append(word_vecs)
            i += batch_size

        embed_dict[story] = np.vstack(story_embeddings)  # (num_words, 768)

    return embed_dict


def make_downsampled_trimmed_embedding(dict_embed, data):
    '''
    Downsamples word vectors to TR resolution via Lanczos interpolation, then
    trims the first 10 TRs and last 5 TRs to align with the pre-trimmed fMRI data.
    Returns a dictionary of {story: array of shape (tr_num, embedding_dim)}.
    '''
    keys = list(dict_embed.keys())
    dict_ds = ppc.downsample_word_vectors(keys, dict_embed, data)
    for key in keys:
        dict_ds[key] = dict_ds[key][10:-5, :]
    return dict_ds


def make_lagged(dict_embed, delays=[1, 2, 3, 4]):
    '''
    Appends lagged copies of each story embedding along the feature axis,
    capturing hemodynamic delays. Default delays of [1,2,3,4] TRs are used.
    Returns a dictionary of {story: lagged embedding}.
    '''
    keys = list(dict_embed.keys())
    for key in keys:
        dict_embed[key] = ppc.make_delayed(dict_embed[key], delays)
    return dict_embed





def get_bert_embedding(
    text_file_path=TEXT_FILE_PATH,
    subject2_data_path=SUBJECT2_DATA_PATH,
    subject3_data_path=SUBJECT3_DATA_PATH,
    output_path="results/bert_embedding.pkl",
    test_size=0.3,
    random_state=1,
    delays=[1, 2, 3, 4],
    model_name='bert-base-uncased',
    device='cpu',
    batch_size=64,
):
    print("Loading data and getting final story list...")
    rawdata, final_story_list = make_data(text_file_path, subject2_data_path, subject3_data_path)

    print("Making train and test splits...")
    train_stories, test_stories = make_splits(final_story_list, test_size, random_state)

    print(f"Loading BERT model '{model_name}'...")
    bert_model, tokenizer = get_bert_model(model_name)

    print("Making BERT embeddings for train and test sets...")
    train_bert_embedding = make_bert_embedding(rawdata, train_stories, bert_model, tokenizer, device, batch_size)
    test_bert_embedding  = make_bert_embedding(rawdata, test_stories,  bert_model, tokenizer, device, batch_size)

    print("Downsampling and trimming embeddings...")
    train_bert_embedding = make_downsampled_trimmed_embedding(train_bert_embedding, rawdata)
    test_bert_embedding  = make_downsampled_trimmed_embedding(test_bert_embedding,  rawdata)

    print("Making lagged embeddings...")
    train_bert_embedding = make_lagged(train_bert_embedding, delays)
    test_bert_embedding  = make_lagged(test_bert_embedding,  delays)

    example_train_story = train_stories[0]
    example_test_story  = test_stories[0]
    print(f"Shape of final embedding for example train story '{example_train_story}': {train_bert_embedding[example_train_story].shape}")
    print(f"Shape of final embedding for example test story  '{example_test_story}':  {test_bert_embedding[example_test_story].shape}")

    print(f"Saving BERT embedding to {output_path}...")
    bert_embedding = {"train": train_bert_embedding, "test": test_bert_embedding}
    with open(output_path, "wb") as file:
        pickle.dump(bert_embedding, file)

    return bert_embedding




if __name__ == "__main__":
    get_bert_embedding()
