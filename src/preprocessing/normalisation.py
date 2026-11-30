import re

def normalize_basic(text: str) -> str :
  text = text.lower()
  text = text.strip()
  rex = re.compile(r'\s{2,}')
  text = rex.sub(' ', text)
  return text

print(normalize_basic(" HellO      \nFrOm HeRe "))