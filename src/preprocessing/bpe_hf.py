from tokenizers import Tokenizer, models, trainers, pre_tokenizers
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "train_stemmed.csv"


def load_training_data():
    df = pd.read_csv(DATA_PATH)
    return df["text"].dropna().tolist()


class BPETokenizer:

    def __init__(self):
        self.tokenizer = Tokenizer(
            models.BPE(unk_token="[UNK]")
        )

        self.tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()

    def train(self, corpus, vocab_size=8000):
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=["[PAD]", "[UNK]"]
        )

        self.tokenizer.train_from_iterator(corpus, trainer)

        pad_id = self.tokenizer.token_to_id("[PAD]")

        self.tokenizer.enable_padding(
            pad_id=pad_id,
            pad_token="[PAD]",
            length=128
        )

        self.tokenizer.enable_truncation(max_length=128)

    def encode(self, text):
        return self.tokenizer.encode(text).ids

    def tokenize(self, text):
        return self.tokenizer.encode(text).tokens

    def save(self, filepath):
        self.tokenizer.save(str(filepath))

    @classmethod
    def load(cls, filepath):
        instance = cls()
        instance.tokenizer = Tokenizer.from_file(str(filepath))
        return instance
      
articles = load_training_data()

tokenizer = BPETokenizer()
tokenizer.train(articles, vocab_size=16000)

tokenizer.save(f"{PROJECT_ROOT}/models/bpe_tokenizer.json")