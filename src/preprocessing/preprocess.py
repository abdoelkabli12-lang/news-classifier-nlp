import normalisation as norm
import lemmatization as lemma
import tokenization as tokenizer


def preprocess_text(text: str):
  processed = norm.normalize_punctuation(text)
  processed = lemma.lemmatize_text(processed)
  return processed
