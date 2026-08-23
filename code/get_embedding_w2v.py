import pickle
import numpy as np
import gensim.downloader as api

# get some helper functions from get_embedding_bow.py
from get_embedding_bow import make_data, make_splits,make_downsampled_trimmed_embedding, make_lagged

LOCAL_ROOT = '/ocean/projects/mth250011p/yzhou33/lab3_results' # change it specifically for your own directory 

TEXT_FILE_PATH = "/ocean/projects/mth250011p/shared/215a/final_project/data/raw_text.pkl"
SUBJECT2_DATA_PATH = "/ocean/projects/mth250011p/shared/215a/final_project/data/subject2/"
SUBJECT3_DATA_PATH = "/ocean/projects/mth250011p/shared/215a/final_project/data/subject3/"


#Loading pre-trained Word2Vec embeddings from Google News corpus.
def get_word2vec_model( word2vec_path = 'word2vec-google-news-300'):
    '''
    Loads the pre-trained Word2Vec embeddings from the specified path.
    '''
    word2vec_model = api.load(word2vec_path)
    return word2vec_model

#Creating Word2Vec embeddings for all words in each story.
def make_word2vec_embed(data, stories, model):
    '''
    Creates Word2Vec embeddings for all words in each story.
    Args:
        data: DataSequence containing the raw text data for each story.
        stories: List of stories to create embeddings for.
        model: Pre-trained Word2Vec model.
    '''
    embed_dict = {}
    # get the embedding dimension from the model
    embedding_dim = model.vector_size

    for story in stories:
        text = data[story].__dict__["data"] #raw text
        story_embed = np.zeros((len(text), embedding_dim)) #initializing embedding matrix
        for i, word in enumerate(text):
            try:
                story_embed[i] = model[word]
            #skipping words not in the vocabulary (leaving as zeros)
            except KeyError:
                continue
        embed_dict[story] = story_embed
    return embed_dict



# main function for get word2vec embedding
def get_word2vec_embedding(
    text_file_path=TEXT_FILE_PATH,
    subject2_data_path=SUBJECT2_DATA_PATH,
    subject3_data_path=SUBJECT3_DATA_PATH,
    output_path=f"{LOCAL_ROOT}/embeddings/w2v_embedding.pkl",
    word2vec_path = 'word2vec-google-news-300',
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

    print(f"Making Word2Vec embedding for train and test sets...")
    # step 3: load the pre-trained Word2Vec model and create Word2Vec embeddings for all words in each story
    word2vec_model = get_word2vec_model(word2vec_path)
    train_w2v_embedding = make_word2vec_embed(rawdata, train_stories, word2vec_model)
    test_w2v_embedding = make_word2vec_embed(rawdata, test_stories, word2vec_model)

    # step 4: make the downsampled and trimmed embedding of the stories, using the downsampled word vectors
    train_w2v_embedding = make_downsampled_trimmed_embedding(train_w2v_embedding, rawdata)
    test_w2v_embedding = make_downsampled_trimmed_embedding(test_w2v_embedding, rawdata)

    # step 5: make the lagged embedding of the stories, using the downsampled and trimmed embedding
    train_w2v_embedding = make_lagged(train_w2v_embedding, delays)
    test_w2v_embedding = make_lagged(test_w2v_embedding, delays)

    # Check the shapes of the final embeddings for one story in train and test sets
    example_train_story = train_stories[0]
    example_test_story = test_stories[0]
    print(f"Shape of final embedding for example train story '{example_train_story}': {train_w2v_embedding[example_train_story].shape}")
    print(f"Shape of final embedding for example test story '{example_test_story}': {test_w2v_embedding[example_test_story].shape}")

    # return a dictionary of {story: lagged embedding} for both train and test sets and saved to pickle files
    print(f"Saving the word2vec embedding to {output_path}...")
    w2v_embedding = {"train": train_w2v_embedding, "test": test_w2v_embedding}
    with open(output_path, "wb") as file:
        pickle.dump(w2v_embedding, file)

    return w2v_embedding


if __name__ == "__main__":
    w2v_embedding = get_word2vec_embedding()