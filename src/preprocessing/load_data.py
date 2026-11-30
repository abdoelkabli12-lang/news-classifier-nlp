from pathlib import Path
from datasets import load_dataset

def load_data():
    ds = load_dataset("fancyzhx/ag_news")

    train_df = ds["train"].to_pandas()
    test_df = ds["test"].to_pandas()

    raw_dir = Path(__file__).resolve().parent.parent.parent / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    train_path = raw_dir / "train.csv"
    test_path = raw_dir / "test.csv"

    train_df.to_csv(train_path, index=False, encoding="utf-8")
    test_df.to_csv(test_path, index=False, encoding="utf-8")

    print(f"Saved {len(train_df)} train rows to {train_path}")
    print(f"Saved {len(test_df)} test rows to {test_path}")
    print(f"dataset train shapes: {train_df.shape}")
    print(f"dataset test shapes: {test_df.shape}")
    print(f"statistiques descriptives : {train_df.describe}")
    print(f"les valeurs manquantes : {train_df.isna().sum()}")

load_data()





