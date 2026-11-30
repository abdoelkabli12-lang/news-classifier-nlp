import normalisation as norm

def word_tokenize(text:str) :
  text = norm.normalize_punctuation(text)
  tokens = text.split()
  return tokens

print(word_tokenize("Hello, world!"))