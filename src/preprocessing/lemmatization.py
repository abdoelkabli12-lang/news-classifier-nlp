import spacy
nlp = spacy.load("en_core_web_sm")
  
def lemmatize_text(text: str) :
  processed_txt = nlp(text)
  new_str = ""
  lemmas = []
  for token in processed_txt:
    lemmas.append(token.lemma_)
  new_str = " ".join(lemmas)
  return new_str
