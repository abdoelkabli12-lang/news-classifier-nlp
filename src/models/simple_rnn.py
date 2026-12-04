import tensorflow as tf
from tensorflow.keras import layers


def build_simple_rnn_bpe(vocab_size: int,
    max_len: int,
    embedding_dim: int = 100,
    hidden_units: int = 128,
    num_classes: int = 4,
    learning_rate: float = 1e-3
):
    model = tf.keras.Sequential(
        [
            layers.Input(shape=(max_len,), dtype="int32"),
            layers.Embedding(
                input_dim=vocab_size,
                output_dim=embedding_dim,
                mask_zero=True,
            ),
            layers.SimpleRNN(units=hidden_units, return_sequences=False),
            layers.Dense(units=num_classes, activation="softmax"),
        ],
        name="simple_rnn_bpe_baseline",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model



def build_simple_rnn_glove(
    max_len: int,
    embedding_dim: int = 100,
    hidden_units: int = 128,
    num_classes: int = 4,
    learning_rate: float = 1e-3
):
    model = tf.keras.Sequential(
        [
            layers.Input(shape=(max_len, embedding_dim), dtype="float32"),
            layers.Masking(mask_value=0.0),
            layers.SimpleRNN(units=hidden_units, return_sequences=False),
            layers.Dense(units=num_classes, activation="softmax"),
        ],
        name="simple_rnn_glove_baseline",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model