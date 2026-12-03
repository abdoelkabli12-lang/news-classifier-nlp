
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

# Add project root to Python's module search path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.normalisation import normalize_basic, normalize_punctuation
from src.preprocessing.lemmatization import lemmatize_text
from src.preprocessing.tokenization import BPETokenizer, word_tokenize
from src.preprocessing.preprocess import (
    train_BPETokenizer,
    preprocess_text,
    preprocess_words,
    preprocess_bpe,
)


def test_normalization():
    assert normalize_basic("  HELLO   WORLD  ") == "hello world"
    assert normalize_punctuation("Hello, world!") == "hello world"
    assert normalize_punctuation("") == ""
    print("[PASS] Normalization")


def test_lemmatization():
    result = lemmatize_text("The students are studying and running.")
    assert "student" in result
    assert "study" in result
    assert "run" in result
    assert lemmatize_text("") == ""
    print("[PASS] Lemmatization")


def test_word_tokenization():
    assert word_tokenize("Hello, world!") == ["hello", "world"]
    assert word_tokenize("") == []
    print("[PASS] Word tokenization")


def test_preprocess_text():
    result = preprocess_text("The students are studying machine learning.")
    assert isinstance(result, str)
    assert "student" in result
    assert "study" in result
    assert preprocess_text("") == ""
    print("[PASS] Text preprocessing")


def test_preprocess_words():
    result = preprocess_words("Hello, students! They are learning NLP.")
    assert isinstance(result, list)
    assert all(isinstance(token, str) for token in result)
    assert result == ["hello", "students", "they", "are", "learning", "nlp."]
    assert preprocess_words("") == []
    print("[PASS] Word preprocessing")


def test_bpe():
    corpus = [
        "low lower lowest",
        "low lower",
        "learning learner learned",
        "machine learning models",
    ]

    tokenizer = train_BPETokenizer(corpus)

    assert len(tokenizer.merges) == 30

    result = preprocess_bpe(
        "The students are studying machine learning.",
        tokenizer,
    )

    assert isinstance(result, list)
    assert len(result) > 0

    unseen = preprocess_bpe("Extraordinary vocabulary", tokenizer)
    assert isinstance(unseen, list)
    assert len(unseen) > 0

    assert preprocess_bpe("", tokenizer) == []

    print("[PASS] BPE training and inference")


def test_bpe_save_load():
    corpus = [
        "low lower lowest",
        "low lower",
        "learning learner learned",
    ]

    tokenizer = train_BPETokenizer(corpus)

    with TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "bpe_test.json"

        tokenizer.save(path)
        loaded_tokenizer = BPETokenizer.load(path)

        assert loaded_tokenizer.merges == tokenizer.merges

        original = preprocess_bpe("low learning", tokenizer)
        loaded = preprocess_bpe("low learning", loaded_tokenizer)

        assert original == loaded

    print("[PASS] BPE save/load")


if __name__ == "__main__":
    test_normalization()
    test_lemmatization()
    test_word_tokenization()
    test_preprocess_text()
    test_preprocess_words()
    test_bpe()
    test_bpe_save_load()

    print("\nAll preprocessing tests passed!")
