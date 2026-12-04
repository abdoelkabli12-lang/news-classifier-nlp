import src.preprocessing.normalisation as norm
from collections import Counter
import json
from pathlib import Path

def word_tokenize(text:str) :
  """Normalize punctuation and split text into individual words."""
  text = norm.normalize_punctuation(text)
  tokens = text.split()
  return tokens

class BPETokenizer:
  def __init__ (self) :
    """Initialize the BPE tokenizer with an empty list of merge rules."""
    self.merges = []

  def fit (self, corpus, num_merges = 30) :
    """Train the tokenizer by learning the most frequent adjacent pairs and storing their merge rules."""
    self.merges = []
    words = corpus.split()
    frequency = Counter(words)
    tuple_freq = {}

    for word, freq in frequency.items():
      word = tuple(word)
      tuple_freq[word] = freq
    word_freqs = tuple_freq
    for _ in range(num_merges) :
      pair_freq = self.get_pair_frequencies(word_freqs)
      most_freq = self.get_most_frequent_pair(pair_freq)
      if most_freq is None:
        break
      self.merges.append(most_freq)
      word_freqs = self.merge_pair(word_freqs, most_freq)
    return word_freqs

  def get_pair_frequencies(self, word_freqs) :
    """Calculate the total frequency of every adjacent symbol pair across the vocabulary."""
    pairs_dic = {}
    pairs_tuple = ()
    for tuple, freq in word_freqs.items():
      for i in range(len(tuple) - 1):
        pairs_tuple = (tuple[i], tuple[i+1])
        if pairs_dic.get(pairs_tuple, 0) == 0:
          pairs_dic[pairs_tuple] = freq
        else : 
          pairs_dic[pairs_tuple] = pairs_dic.get(pairs_tuple) + freq
    return pairs_dic

  def get_most_frequent_pair(self, pairs_dict) :
    """Return the most frequent adjacent pair, or None if no pairs exist."""
    if len(pairs_dict) == 0 : 
      return None
    most_freq = max(pairs_dict, key=pairs_dict.get)
    return most_freq

  def merge_pair(self, word_freqs, pair) :
    """Merge every occurrence of a selected adjacent pair across the vocabulary."""
    comb_pair = pair[0] + pair[1]
    new_word_freqs = {}
    for word, freq in word_freqs.items():
      new_word = []
      i = 0
      while i <= len(word) - 1:
        if i == len(word) - 1:
          new_word.append(word[i])
          i += 1
        elif word[i] + word[i+1] == comb_pair:
          new_word.append(comb_pair)
          i += 2
        else:
          new_word.append(word[i])
          i += 1
      new_word = tuple(new_word)
      new_word_freqs[new_word] = freq
    return new_word_freqs

  def merge_word(self, word, pair) :
    """Apply one learned merge rule to a single word represented as a tuple of symbols."""
    comb_pair = pair[0] + pair[1]
    new_word = []
    i = 0
    while i <= len(word) - 1 :
      if i == len(word) - 1:
        new_word.append(word[i])
        i += 1
      elif (word[i], word[i+1]) == pair:
        new_word.append(comb_pair)
        i += 2
      else:
        new_word.append(word[i])
        i += 1
    return tuple(new_word)

  def tokenize(self, text) :
    """Tokenize text into subword units by applying the learned BPE merges in order."""
    words = text.split()
    char_tuples = []

    for word in words:
      char_tuples.append(tuple(word))

    for merge in self.merges :
      new_merge = []
      for word in char_tuples:
        word = self.merge_word(word, merge)
        new_merge.append(word)
      char_tuples = new_merge
    return char_tuples

  def save(self, filepath):
    with open(filepath, "w", encoding="utf-8") as file:
        json.dump(self.merges, file)


  @classmethod
  def load(cls, filepath):
      tokenizer = cls()

      with open(filepath, "r", encoding="utf-8") as file:
          tokenizer.merges = [tuple(pair) for pair in json.load(file)]

      return tokenizer
