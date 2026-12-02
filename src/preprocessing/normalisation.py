import re

def normalize_basic(text: str) -> str :
  text = text.lower()
  text = text.strip()
  rex = re.compile(r'\s{2,}')
  text = rex.sub(' ', text)
  return text

# print(normalize_basic(" HellO      \nFrOm HeRe "))


def normalize_punctuation(text:str) -> str :
  dot_rex = re.compile(r'\.(?=\s)')
  com_rex = re.compile(r'[,\\]')
  mark_rex = re.compile(r'[!?]')
  text = com_rex.sub(' ', text)
  text = dot_rex.sub('', text)
  text = mark_rex.sub('', text)
  text = normalize_basic(text)
  return text

# print(normalize_punctuation(normalize_basic("U.S. economy")))
# print(normalize_basic(normalize_punctuation("Markets fell, Stocks recovered.")))
# print(normalize_punctuation("Growth reached-9 55.8bn!!!!"))