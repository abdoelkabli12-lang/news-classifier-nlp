import normalisation as norm
import lemmatization as lemma
from tokenization import BPETokenizer, word_tokenize

def train_BPETokenizer(corpus: list[str]):
    processed_articles = []

    for article in corpus:
        processed = norm.normalize_punctuation(article)
        processed = lemma.lemmatize_text(processed)
        processed_articles.append(processed)

    processed_corpus = " ".join(processed_articles)

    tokenizer = BPETokenizer()
    tokenizer.fit(processed_corpus)

    return tokenizer

def preprocess_text(text: str):
  processed = norm.normalize_punctuation(text)
  processed = lemma.lemmatize_text(processed)
  return processed


def preprocess_words(text: str) :
  processed = norm.normalize_punctuation(text)
  processed = word_tokenize(processed)
  return processed


def preprocess_bpe(text: str, bpe_tokenizer: BPETokenizer):
    processed = norm.normalize_punctuation(text)
    processed = lemma.lemmatize_text(processed)
    return bpe_tokenizer.tokenize(processed)
