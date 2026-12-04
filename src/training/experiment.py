from pathlib import Path
import runpy
import json
import numpy as np
import pandas as pd

# BPE
from src.preprocessing.bpe_hf import BPETokenizer
from src.features.sequences import text_to_padded_sequences

# GloVe
from src.features.Glove import (
    load_glove_embeddings,
    build_glove_sequences,
    verify_glove_sequences,
)

# Models
from src.models.simple_rnn import (
    build_simple_rnn_bpe,
    build_simple_rnn_glove,
)
from src.models.lstm import (
    build_lstm_bpe,
    build_lstm_glove,
)
from src.models.gru import (
    build_gru_bpe,
    build_gru_glove,
)

# Training
from src.training.trainer import (
    train_model,
    evaluate_model,
    build_callbacks,
    save_model,
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models" / "trained"
TOKENIZER_PATH = PROJECT_ROOT / "models" / "bpe_tokenizer.json"
RESULTS_PATH = PROJECT_ROOT / "results" / "experiment_results.json"

MAX_LENGTH = 128
BPE_VOCAB_SIZE = 8000
EMBEDDING_DIM = 100

EPOCHS = 10
BATCH_SIZE = 32
NUM_CLASSES = 4


# --------------------------------------------------
# 1. Load existing data splits
# --------------------------------------------------

def load_split(filename):
    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    if path.suffix == ".csv":
        df = pd.read_csv(path)

    elif path.suffix == ".py":
        namespace = runpy.run_path(str(path))

        df = next(
            (
                value
                for key, value in namespace.items()
                if key in ["df", "data", "train_df", "val_df", "test_df"]
                and isinstance(value, pd.DataFrame)
            ),
            None
        )

        if df is None:
            raise ValueError(
                f"No DataFrame found in {filename}. "
                "Expose a DataFrame named df, data, or the split-specific name."
            )

    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")

    required_columns = {"text", "label"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"{filename} must contain columns: {required_columns}"
        )

    df = df.dropna(subset=["text", "label"]).copy()

    return (
        df["text"].astype(str).tolist(),
        df["label"].astype(int).to_numpy()
    )


def load_datasets():
    X_train, y_train = load_split("train_stemmed.py")
    X_val, y_val = load_split("val_stemmed.py")
    X_test, y_test = load_split("test_stemmed.py")

    return X_train, y_train, X_val, y_val, X_test, y_test


# --------------------------------------------------
# 2. Prepare BPE sequences
# --------------------------------------------------

def prepare_bpe(X_train, X_val, X_test):

    tokenizer = BPETokenizer()

    tokenizer.train(
        X_train,
        vocab_size=BPE_VOCAB_SIZE
    )

    TOKENIZER_PATH.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(TOKENIZER_PATH)

    X_train_bpe = text_to_padded_sequences(X_train, tokenizer)
    X_val_bpe = text_to_padded_sequences(X_val, tokenizer)
    X_test_bpe = text_to_padded_sequences(X_test, tokenizer)

    vocab_size = tokenizer.tokenizer.get_vocab_size()

    print("\nBPE sequences:")
    print("Train:", X_train_bpe.shape)
    print("Validation:", X_val_bpe.shape)
    print("Test:", X_test_bpe.shape)
    print("Vocabulary size:", vocab_size)

    return X_train_bpe, X_val_bpe, X_test_bpe, vocab_size


# --------------------------------------------------
# 3. Prepare GloVe sequences
# --------------------------------------------------

def prepare_glove(X_train, X_val, X_test):

    print("\nLoading pretrained GloVe embeddings...")

    glove = load_glove_embeddings()

    X_train_glove = build_glove_sequences(
        X_train, glove, MAX_LENGTH
    )

    X_val_glove = build_glove_sequences(
        X_val, glove, MAX_LENGTH
    )

    X_test_glove = build_glove_sequences(
        X_test, glove, MAX_LENGTH
    )

    verify_glove_sequences(X_train_glove, MAX_LENGTH)
    verify_glove_sequences(X_val_glove, MAX_LENGTH)
    verify_glove_sequences(X_test_glove, MAX_LENGTH)

    return X_train_glove, X_val_glove, X_test_glove


# --------------------------------------------------
# 4. Train and evaluate one experiment
# --------------------------------------------------

def run_experiment(
    model_name,
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test
):

    print(f"\n{'=' * 50}")
    print(f"Training: {model_name}")
    print(f"{'=' * 50}")

    model_path = MODEL_DIR / f"{model_name}.keras"

    callbacks = build_callbacks(str(model_path))

    history = train_model(
        model,
        X_train,
        y_train,
        X_val,
        y_val,
        callbacks=callbacks,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE
    )

    results = evaluate_model(model, X_test, y_test)

    save_model(model, str(model_path))

    metrics = {
        "test_loss": float(results[0]),
        "test_accuracy": float(results[1]),
        "epochs_trained": len(history.history["loss"]),
        "model_path": str(model_path)
    }

    print(f"\n{model_name} results:")
    print(metrics)

    return metrics


# --------------------------------------------------
# 5. Run all six experiments
# --------------------------------------------------

def run_all_experiments():

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Load data
    (
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test
    ) = load_datasets()

    print("Dataset loaded successfully.")
    print("Train:", len(X_train))
    print("Validation:", len(X_val))
    print("Test:", len(X_test))

    # Prepare representations
    X_train_bpe, X_val_bpe, X_test_bpe, vocab_size = prepare_bpe(
        X_train, X_val, X_test
    )

    X_train_glove, X_val_glove, X_test_glove = prepare_glove(
        X_train, X_val, X_test
    )

    results = {}

    # Model configurations
    experiments = [
        (
            "simple_rnn_bpe",
            build_simple_rnn_bpe(
                vocab_size=vocab_size,
                max_len=MAX_LENGTH,
                embedding_dim=EMBEDDING_DIM,
                num_classes=NUM_CLASSES
            ),
            X_train_bpe, X_val_bpe, X_test_bpe
        ),
        (
            "simple_rnn_glove",
            build_simple_rnn_glove(
                max_len=MAX_LENGTH,
                embedding_dim=EMBEDDING_DIM,
                num_classes=NUM_CLASSES
            ),
            X_train_glove, X_val_glove, X_test_glove
        ),
        (
            "lstm_bpe",
            build_lstm_bpe(
                vocab_size=vocab_size,
                max_len=MAX_LENGTH,
                embedding_dim=EMBEDDING_DIM,
                num_classes=NUM_CLASSES
            ),
            X_train_bpe, X_val_bpe, X_test_bpe
        ),
        (
            "lstm_glove",
            build_lstm_glove(
                max_len=MAX_LENGTH,
                embedding_dim=EMBEDDING_DIM,
                num_classes=NUM_CLASSES
            ),
            X_train_glove, X_val_glove, X_test_glove
        ),
        (
            "gru_bpe",
            build_gru_bpe(
                vocab_size=vocab_size,
                max_len=MAX_LENGTH,
                embedding_dim=EMBEDDING_DIM,
                num_classes=NUM_CLASSES
            ),
            X_train_bpe, X_val_bpe, X_test_bpe
        ),
        (
            "gru_glove",
            build_gru_glove(
                max_len=MAX_LENGTH,
                embedding_dim=EMBEDDING_DIM,
                num_classes=NUM_CLASSES
            ),
            X_train_glove, X_val_glove, X_test_glove
        )
    ]

    for name, model, x_train, x_val, x_test in experiments:

        results[name] = run_experiment(
            model_name=name,
            model=model,
            X_train=x_train,
            y_train=y_train,
            X_val=x_val,
            y_val=y_val,
            X_test=x_test,
            y_test=y_test
        )

    # Save experiment results
    with open(RESULTS_PATH, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\nAll experiments completed.")
    print(f"Results saved to: {RESULTS_PATH}")

    return results


if __name__ == "__main__":
    run_all_experiments()