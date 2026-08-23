import pickle
import numpy as np
import pathlib
import urllib.request
import zipfile
import gensim.downloader as api

# get some helper functions from get_embedding_bow.py
from get_embedding_bow import make_data, make_splits,make_downsampled_trimmed_embedding, make_lagged

LOCAL_ROOT = '/ocean/projects/mth250011p/yzhou33/lab3_results' # change it specifically for your own directory 

TEXT_FILE_PATH = "/ocean/projects/mth250011p/shared/215a/final_project/data/raw_text.pkl"
SUBJECT2_DATA_PATH = "/ocean/projects/mth250011p/shared/215a/final_project/data/subject2/"
SUBJECT3_DATA_PATH = "/ocean/projects/mth250011p/shared/215a/final_project/data/subject3/"


# def get_glove_model(glove_dir = pathlib.Path("../results/glove"), 
#                     glove_file_name = "glove.6B.300d.txt", glove_zip_name = "glove.6B.zip"):
#     '''
    
#     Downloads and loads the pre-trained GloVe embeddings from the specified directory and file name.
#     '''
#     glove_dir.mkdir(parents=True, exist_ok=True)

#     glove_file = glove_dir / glove_file_name
#     zip_path = glove_dir / glove_zip_name

#     if not glove_file.exists():
#         print("Downloading GloVe embeddings (this may take some time)...")
#         url = "https://nlp.stanford.edu/data/glove.6B.zip"
#         urllib.request.urlretrieve(url, zip_path)

#         with zipfile.ZipFile(zip_path, "r") as zip_ref:
#             zip_ref.extractall(glove_dir)

#         zip_path.unlink(missing_ok=True)

#     glove_model = {}
#     with open(glove_file, "r", encoding="utf-8") as f:
#         for line in f:
#             values = line.strip().split()
#             word = values[0]
#             vector = np.array(values[1:], dtype="float32")
#             glove_model[word] = vector

#     print(f"Loaded {len(glove_model)} GloVe word vectors")
#     return glove_model

# change to api calling from url downloading
def get_glove_model(glove_model_name = "glove-wiki-gigaword-300" ):
    glove_model = api.load(glove_model_name)
    print(f"Loaded {len(glove_model)} GloVe word vectors")
    return glove_model

def make_glove_embed(data, stories, glove_model):
    '''
    creating GloVe embeddings for all words in each story 
    '''
    embed_dict = {}
    embedding_dim = glove_model["the"].shape[0]  # get the embedding dimension from the model
    for story in stories:
        text = data[story].__dict__["data"]
        story_embed = np.zeros((len(text), embedding_dim))
        for i, word in enumerate(text):
            if word in glove_model:
                # by getting word embeddins for glove
                story_embed[i] = glove_model[word]
        embed_dict[story] = story_embed
    return embed_dict

# main function for get glove embedding
def get_glove_embedding(
    text_file_path=TEXT_FILE_PATH,
    subject2_data_path=SUBJECT2_DATA_PATH,
    subject3_data_path=SUBJECT3_DATA_PATH,
    output_path=f"{LOCAL_ROOT}//embeddings/glove_embedding.pkl",
    glove_model_name = "glove-wiki-gigaword-300",
    test_size=0.3,
    random_state=1,
    delays = [1,2,3,4]
):
    print("Loading data and getting final story list...")
    # step 1: load the data and get the final story list
    rawdata, final_story_list = make_data(text_file_path, subject2_data_path, subject3_data_path)

    print(f"Making train and test splits...")
    # step 2: split the story list into train and test sets
    train_stories, test_stories = make_splits(final_story_list, test_size, random_state)

    print(f"Making GloVe embedding for train and test sets...")
    # step 3: load the pre-trained GloVe model and create GloVe embeddings for all words in each story
    glove_model = get_glove_model(glove_model_name)
    train_glove_embedding = make_glove_embed(rawdata, train_stories, glove_model)
    test_glove_embedding = make_glove_embed(rawdata, test_stories, glove_model)

    # step 4: make the downsampled and trimmed embedding of the stories, using the downsampled word vectors
    train_glove_embedding = make_downsampled_trimmed_embedding(train_glove_embedding, rawdata)
    test_glove_embedding = make_downsampled_trimmed_embedding(test_glove_embedding, rawdata)

    # step 5: make the lagged embedding of the stories, using the downsampled and trimmed embedding
    train_glove_embedding = make_lagged(train_glove_embedding, delays)
    test_glove_embedding = make_lagged(test_glove_embedding, delays)


    # Check the shapes of the final embeddings for one story in train and test sets
    example_train_story = train_stories[0]
    example_test_story = test_stories[0]
    print(f"Shape of final embedding for example train story '{example_train_story}': {train_glove_embedding[example_train_story].shape}")
    print(f"Shape of final embedding for example test story '{example_test_story}': {test_glove_embedding[example_test_story].shape}")  

    # return a dictionary of {story: lagged embedding} for both train and test sets and saved to pickle files   

    print(f"Saving the GloVe embedding to {output_path}...")
    glove_embedding = {"train": train_glove_embedding, "test": test_glove_embedding}
    with open(output_path, "wb") as file:
        pickle.dump(glove_embedding, file)  
    
    return glove_embedding


if __name__ == "__main__":
    glove_embedding = get_glove_embedding()
