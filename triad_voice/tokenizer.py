import unicodedata

SPECIAL = ["<pad>", "<unk>", "<bos>", "<eos>"]

def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).split())

class Tokenizer:
    def __init__(self, vocabulary):
        self.vocab = list(vocabulary)
        if self.vocab[:4] != SPECIAL or len(set(self.vocab)) != len(self.vocab):
            raise ValueError("Invalid vocabulary")
        self.ids = {c: i for i, c in enumerate(self.vocab)}

    @classmethod
    def fit(cls, texts):
        chars = sorted(set("".join(normalize(t) for t in texts)))
        return cls(SPECIAL + chars)

    def encode(self, text):
        text = normalize(text)
        if not text:
            raise ValueError("Text is empty")
        return [2] + [self.ids.get(c, 1) for c in text] + [3]

    def __len__(self):
        return len(self.vocab)
