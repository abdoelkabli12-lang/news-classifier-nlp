from collections import Counter
import numpy as np


def build_vocab(train_texts, MAX_VOCAB_SIZE=3000):
    counter = Counter()

    for text in train_texts:
        counter.update(str(text).split())


    vocab = {
        "<PAD>": 0, 
        "<UNK>": 1,
    }

    # print(counter)

    most_common_words = counter.most_common(MAX_VOCAB_SIZE - 2)

    for index, (word, _) in enumerate(most_common_words, start=2):
        vocab[word] = index

    return vocab

def analyze_sequence_lengths(texts):
    lengths = np.array([len(str(text).split()) for text in texts])
    return {
        "min": float(np.min(lengths)),
        "median": float(np.median(lengths)),
        "mean": float(np.mean(lengths)),
        "p90": float(np.percentile(lengths, 90)),
        "p95": float(np.percentile(lengths, 95)),
        "max": float(np.max(lengths)),
    }


def text_to_padded_sequences(texts, vocab: dict[str, int],
                             max_len: int, pad_idx: int = 0, unk_idx: int = 1):
    sequences = np.full((len(texts), max_len), pad_idx, dtype=np.int32)
    # print(sequences)

    for i, text in enumerate(texts):
        tokens = str(text).split()[:max_len]
        for j , token in enumerate(tokens):
            sequences[i, j] = vocab.get(token, unk_idx)

    return sequences

def verify_recurrent_shapes(
    X_train_seq: np.ndarray,
    X_val_seq: np.ndarray,
    X_test_seq: np.ndarray,
    vocab_size: int,
    embedding_dim: int = 100,
    hidden_units: int = 128,
    num_classes: int = 4,
    batch_size: int = 32,
):
    print("X_train_seq shape:", X_train_seq.shape)
    print("X_val_seq shape:", X_val_seq.shape)
    print("X_test_seq shape:", X_test_seq.shape)

    batch = X_train_seq[:batch_size]
    print("Input batch shape (batch_size, seq_len):", batch.shape)

    rng = np.random.default_rng(42)
    dummy_emb_table = rng.normal(size=(vocab_size, embedding_dim)).astype(np.float32)
    embedded_batch = dummy_emb_table[batch]
    print("After Embedding shape (batch_size, seq_len, emb_dim):", embedded_batch.shape)

    actual_batch_size = batch.shape[0]

    recurrent_last_step_shape = (actual_batch_size, hidden_units)
    recurrent_all_steps_shape = (actual_batch_size, X_train_seq.shape[1], hidden_units)
    logits_shape = (actual_batch_size, num_classes)

    print("Recurrent output (return_sequences=False):", recurrent_last_step_shape)
    print("Recurrent output (return_sequences=True):", recurrent_all_steps_shape)
    print("Classifier output logits (4 classes):", logits_shape)