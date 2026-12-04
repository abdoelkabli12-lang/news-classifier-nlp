import tensorflow as tf
from tensorflow.keras import layers


def build_lstm_bpe(vocab_size: int,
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
            layers.LSTM(units=hidden_units, return_sequences=False),
            layers.Dense(units=num_classes, activation="softmax"),
        ],
        name="lstm_bpe_baseline",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model



def build_lstm_glove(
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
            layers.LSTM(units=hidden_units, return_sequences=False),
            layers.Dense(units=num_classes, activation="softmax"),
        ],
        name="lstm_glove_baseline",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model