import matplotlib.pyplot as plt
import seaborn as snc
import pandas as pd
from pathlib import Path

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

LABELS = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech",
}


def visualisation():
    raw_dir = Path(__file__).resolve().parent.parent.parent / "data" / "raw"

    train_df = pd.read_csv(raw_dir / "train.csv")
    test_df = pd.read_csv(raw_dir / "test.csv")

    print("Train shape:", train_df.shape, "| Test shape:", test_df.shape)
    print("\nMissing values (train):\n", train_df.isna().sum())
    print("\nMissing values (test):\n", test_df.isna().sum())

    counts = train_df["label"].map(LABELS).value_counts()
    print("\nCategory distribution (train):\n", counts)

    counts.plot(kind="bar", color="#00babc", figsize=(6, 4))
    plt.title("AG News Train Categories")
    plt.xlabel("Category")
    plt.ylabel("Count")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()


    combined_text = train_df["text"].fillna("")
    word_lengths = combined_text.str.split().str.len()

    print("\nWord length stats:")
    print(word_lengths.describe(percentiles=[0.5, 0.9, 0.95, 0.99]))
    print("Duplicate rows in train:", train_df.duplicated(subset=["text"]).sum())

    word_lengths.plot(kind="hist", bins=35, color="#3b82f6", figsize=(6, 4))
    plt.title("Article Word Count Distribution")
    plt.xlabel("Number of Words")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()

    df = train_df.copy()

    df["category"] = df["label"].map(LABELS)
    df["words"] = df["text"].fillna("").str.split().str.len()

    categories = ["World", "Sports", "Business", "Sci/Tech"]
    data = [df[df["category"] == cat]["words"] for cat in categories]

    plt.figure(figsize=(7, 5))
    plt.boxplot(data, tick_labels=categories, vert=True)
    plt.title("Word Count by Category")
    plt.ylabel("Words")
    plt.tight_layout()
    plt.show()


    

visualisation()

