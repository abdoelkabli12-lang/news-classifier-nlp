import gensim.downloader as api
from pathlib import Path
import pandas as pd
import numpy as np

from src.preprocessing.tokenization import word_tokenize


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "train.csv"

MAX_SEQUENCE_LENGTH = 128


def load_training_data():
    df = pd.read_csv(DATA_PATH)
    return df["text"].dropna().tolist()


def load_word_tokenizer(texts):
    return [word_tokenize(str(article)) for article in texts]


def load_glove_embeddings():
    return api.load("glove-wiki-gigaword-100")


def document_embedding(tokens, glove):
    vectors = [
        glove[token]
        for token in tokens
        if token in glove.key_to_index
    ]

    if not vectors:
        return np.zeros(glove.vector_size, dtype=np.float32)

    return np.mean(vectors, axis=0).astype(np.float32)


# Traditional ML: one vector per article
def build_glove_features(texts, glove):
    tokenized_articles = load_word_tokenizer(texts)

    features = np.array([
        document_embedding(article, glove)
        for article in tokenized_articles
    ], dtype=np.float32)

    return features


# Deep learning: one vector per word
def build_glove_sequences(
    texts,
    glove,
    max_length=MAX_SEQUENCE_LENGTH
):
    embedding_dim = glove.vector_size

    sequences = np.zeros(
        (len(texts), max_length, embedding_dim),
        dtype=np.float32
    )

    tokenized_articles = load_word_tokenizer(texts)

    for i, tokens in enumerate(tokenized_articles):

        position = 0

        for token in tokens:

            if token in glove.key_to_index:

                sequences[i, position] = glove[token]
                position += 1

            if position == max_length:
                break

    return sequences


def verify_glove_sequences(sequences, max_length=MAX_SEQUENCE_LENGTH):
    assert sequences.ndim == 3
    assert sequences.shape[1] == max_length
    assert sequences.shape[2] == 100
    assert sequences.dtype == np.float32
    assert np.isfinite(sequences).all()

    print("GloVe sequence shape:", sequences.shape)
    print("Sequence length:", sequences.shape[1])
    print("Embedding dimension:", sequences.shape[2])
    print("GloVe sequence verification passed.")