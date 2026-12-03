import pandas as pd
from pathlib import Path

from preprocess import train_BPETokenizer

training_data = pd.read_csv("data/raw/train.csv")

training_corpus = training_data["text"].sample(
    n=10000,
    random_state=42
).tolist()

bpe_tokenizer = train_BPETokenizer(training_corpus)

save_path = Path("models/bpe_tokenizer.json")
save_path.parent.mkdir(parents=True, exist_ok=True)

bpe_tokenizer.save(save_path)

print(f"Learned merges: {len(bpe_tokenizer.merges)}")
print(f"Tokenizer saved to: {save_path}")