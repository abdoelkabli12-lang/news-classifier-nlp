import pandas as pd
from pathlib import Path
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split

nltk.download("stopwords", quiet=True)

STOP_WORDS = set(stopwords.words("english")) - {"not", "no", "nor"}
STEMMER = PorterStemmer()

def cleaning_text_by_stemming(text: str):
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"http\S+|www\S+|&\w+;|#\d+;|\bquot\b", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [
        STEMMER.stem(word)
        for word in text.split()
        if word not in STOP_WORDS and len(word) > 1
    ]

    return " ".join(tokens)

def split_and_process():
    raw_dir = Path(__file__).resolve().parent.parent.parent / "data" / "raw"
    
    train_df = pd.read_csv(raw_dir / "train.csv")
    test_df = pd.read_csv(raw_dir / "test.csv")
    processed_dir = raw_dir / "processed"

    train_dataframe , validation_dataframe = train_test_split(
        train_df, test_size=0.1 , random_state=42, stratify=train_df["label"]
    )

    validation_dataframe.to_csv(raw_dir / "valid.csv", index=False)

    # splits = {
    #     "train": train_dataframe,
    #     "val": validation_dataframe,
    #     "test": test_df,
    # }

    # for name, df in splits.items():
    #     df = df.copy()
    #     df["clean_text"] = df["text"].apply(cleaning_text_by_stemming)
    #     df.to_csv(processed_dir / f"{name}_stemmed.csv", index=False)
    #     print(f"Saved {name}_stemmed.csv ({len(df)} rows)")


split_and_process()