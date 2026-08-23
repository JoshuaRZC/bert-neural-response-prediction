import pickle
import numpy as np
from sklearn.model_selection import train_test_split
import preprocessing as ppc
from pathlib import Path
import sys
import os
from collections import Counter

LOCAL_ROOT = '/ocean/projects/mth250011p/yzhou33/lab3_results' # change it specifically for your own directory 

TEXT_FILE_PATH = "/ocean/projects/mth250011p/shared/215a/final_project/data/raw_text.pkl"
SUBJECT2_DATA_PATH = "/ocean/projects/mth250011p/shared/215a/final_project/data/subject2/"
SUBJECT3_DATA_PATH = "/ocean/projects/mth250011p/shared/215a/final_project/data/subject3/"


def make_data(
    text_file_path=TEXT_FILE_PATH,
    subject2_data_path=SUBJECT2_DATA_PATH,
    subject3_data_path=SUBJECT3_DATA_PATH,
):  
    '''
    Loads the raw text data and the subject data, and returns the raw data exluding the stories that are not in subject data, and the final story list.
    '''

    # load the raw text data
    cwd = Path.cwd().resolve()
    for parent in [cwd, *cwd.parents]:
        if (parent / "ridge_utils").exists():
            sys.path.insert(0, str(parent))
            break
    with open(text_file_path, "rb") as file:
        rawdata = pickle.load(file)

    # load the subject data
    files_subject2 = os.listdir(subject2_data_path)
    # get all the stories list
    story_list_subject2 = [f[:-4] for f in files_subject2 if f.endswith(".npy")]
    files_subject3 = os.listdir(subject3_data_path)
    story_list_subject3 = [f[:-4] for f in files_subject3 if f.endswith(".npy")]

    # exclude the stories that are not in subject data
    exluded_stories_subject2 = set(rawdata.keys()) - set(story_list_subject2)
    exluded_stories_subject3 = set(rawdata.keys()) - set(story_list_subject3)
    # get the final stories list
    final_story_list = list(set(rawdata.keys()) - exluded_stories_subject2 - exluded_stories_subject3)
    
    final_story_list.sort() # sort the list otherwise the result contains randomness
    
    print(f"Number of stories after exclusion: {len(final_story_list)}")

    # return the raw data exluding the stories that are not in subject data, and the final story list
    rawdata = {story: rawdata[story] for story in final_story_list}
    return rawdata, final_story_list


def make_splits(story_list, test_size=0.3, random_state=1):
    '''
    Splits the story list into train and test sets.
    '''
    train_stories, test_stories = train_test_split(story_list, test_size=test_size, random_state=random_state)
    return train_stories, test_stories


def make_bow_topwords(data, train_stories, p):
    '''
    Makes the bag-of-words representation of the stories, using the top p most common words in the training set.
    Returns the list of top p words.
    '''
    words = [item for story in train_stories for item in data[story].__dict__["data"]]
    counter = Counter(words)
    top = counter.most_common(p)
    top_words = [word for word, _ in top]
    return top_words


def make_bow_embedding(data, story_list, top_words):
    '''
    Makes the bag-of-words representation of the stories, using the top p most common words in the training set.
    Returns a dictionary of {story: bow representation}.
    '''

    bow_dict = {}
    for story in story_list:
        text = data[story].__dict__["data"]
        bow = np.zeros((len(text), len(top_words)))
        for i in range(len(bow)):
            if text[i] in top_words:
                index = top_words.index(text[i])
                bow[i, index] = 1
        bow_dict[story] = bow
    
    return bow_dict

def make_downsampled_trimmed_embedding(dict_embed, data):
    '''
    Makes the downsampled and trimmed embedding of the stories, using the downsampled word vectors.
    Returns a dictionary of {story: downsampled and trimmed embedding}.
    We downsample the word vectors using Lanczos interpolation, then trim the first
    10 TRs and last 5 TRs of the downsampled embedding to match the pre-trimmed
    fMRI responses.
    The final ouput embedding will have the shape of (tr_num, embedding_dim), where tr_num matches the number of fMRI responses, and embedding_dim is the dimension of the word vectors.
    '''
    keys = list(dict_embed.keys())
    dict_ds = ppc.downsample_word_vectors(keys, dict_embed, data)
    for key in keys:
        dict_ds[key] = dict_ds[key][10:-5, :]
    return dict_ds

def make_lagged(dict_embed, delays = [1,2,3,4]):
    ''' 
    Makes the lagged embedding of the stories.
    Returns a dictionary of {story: lagged embedding}.
    By default, we use the delays of [1,2,3,4], which means that we will use the embeddings of the previous 4 time points to make the lagged embedding.
    '''

    keys = list(dict_embed.keys())
    for key in keys:
        dict_embed[key] = ppc.make_delayed(dict_embed[key], delays)
    return dict_embed


# main function for get bow embedding
def get_bow_embedding(
    text_file_path=TEXT_FILE_PATH,
    subject2_data_path=SUBJECT2_DATA_PATH,
    subject3_data_path=SUBJECT3_DATA_PATH,
    output_path=f"{LOCAL_ROOT}/embeddings/bow_embedding.pkl",
    test_size=0.3,
    random_state=1,
    top_p_words= 300,
    delays = [1,2,3,4]
):

    # step 1: load the data and get the final story list
    print("Loading data and getting final story list...")
    rawdata, final_story_list = make_data(text_file_path, subject2_data_path, subject3_data_path)

    print(f"Making train and test splits...")
    # step 2: split the story list into train and test sets
    train_stories, test_stories = make_splits(final_story_list, test_size, random_state)

    print(f"Making bag-of-words embedding for train and test sets...")
    # step 3: make the bag-of-words representation of the stories, using the top p most common words in the training set
    top_words = make_bow_topwords(rawdata, train_stories, top_p_words)
    train_bow_embedding = make_bow_embedding(rawdata, train_stories, top_words)
    test_bow_embedding = make_bow_embedding(rawdata, test_stories, top_words)

    # step 4: make the downsampled and trimmed embedding of the stories, using the downsampled word vectors
    train_bow_embedding = make_downsampled_trimmed_embedding(train_bow_embedding, rawdata)
    test_bow_embedding = make_downsampled_trimmed_embedding(test_bow_embedding, rawdata)

    # step 5: make the lagged embedding of the stories, using the downsampled and trimmed embedding
    train_bow_embedding = make_lagged(train_bow_embedding, delays)
    test_bow_embedding = make_lagged(test_bow_embedding, delays)

    # Check the shapes of the final embeddings for one story in train and test sets
    example_train_story = train_stories[0]
    example_test_story = test_stories[0]
    print(f"Shape of final embedding for example train story '{example_train_story}': {train_bow_embedding[example_train_story].shape}")
    print(f"Shape of final embedding for example test story '{example_test_story}': {test_bow_embedding[example_test_story].shape}")
    
    # return a dictionary of {story: lagged embedding} for both train and test sets and saved to pickle files
    print(f"Saving the bow embedding to {output_path}...")
    bow_embedding = {"train": train_bow_embedding, "test": test_bow_embedding}
    with open(output_path, "wb") as file:
        pickle.dump(bow_embedding, file)

    return bow_embedding
    

if __name__ == "__main__":
    bow_embedding = get_bow_embedding()
