import gensim.downloader as api
from pathlib import Path
import pandas as pd
import numpy as np

from src.preprocessing.tokenization import word_tokenize

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "train.csv"


def load_training_data():
    df = pd.read_csv(DATA_PATH)
    return df["text"].dropna().tolist()


def load_word_tokenizer():
    articles = load_training_data()
    return [word_tokenize(article) for article in articles]


def load_glove_embeddings():
    return api.load("glove-wiki-gigaword-100")


def document_embedding(tokens, glove):
    vectors = [
        glove[token]
        for token in tokens
        if token in glove.key_to_index
    ]

    if not vectors:
        return np.zeros(glove.vector_size)

    return np.mean(vectors, axis=0)


def build_glove_features():
    articles = load_word_tokenizer()
    glove = load_glove_embeddings()

    features = np.array([
        document_embedding(article, glove)
        for article in articles
    ])

    return features