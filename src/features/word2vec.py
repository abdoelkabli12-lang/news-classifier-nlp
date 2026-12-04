from gensim.models import Word2Vec
from pathlib import Path
from src.preprocessing.tokenization import BPETokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TOKENIZER_PATH = PROJECT_ROOT / "models" / "bpe_tokenizer.json"

def load_bpe_tokenizer():
    return BPETokenizer.load(TOKENIZER_PATH)

def train_word2vec_cbow(
    train_texts,
    vector_size: int = 100,
    window: int = 5,
    min_count: int = 2,
    epochs: int = 10,
):
    sentences = [
        str(text).split()
        for text in train_texts
        if str(text).strip()
    ]

    if not sentences:
        raise ValueError("train_texts est vide.")

    w2v_model = Word2Vec(
        sentences=sentences,
        vector_size=vector_size,
        epochs=epochs,
        window=window,
        min_count=min_count,
        sg=0,
        workers=4,
        seed=42,
    )

    w2v_model.train(sentences, total_examples=len(load_bpe_tokenizer()), epochs=epochs)
    
    return w2v_model

def train_word2ve_skip_gram(
    train_texts,
    vector_size: int = 100,
    window: int = 5,
    min_count: int = 2,
    epochs: int = 10,
) :
    
    w2v_model = Word2Vec(
    sentences=load_bpe_tokenizer,
    vector_size=vector_size,
    window=window,
    min_count=min_count,
    sg=1,
    workers=4,
    seed=42,
)

    w2v_model.train(load_bpe_tokenizer, total_examples=len(load_bpe_tokenizer), epochs=epochs)

    return w2v_model