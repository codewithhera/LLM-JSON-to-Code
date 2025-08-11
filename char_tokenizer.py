class CharTokenizer:
    def __init__(self, texts):
        chars = sorted(set("".join(texts)))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}

    def encode(self, text):
        return [self.stoi[ch] for ch in text if ch in self.stoi]

    def decode(self, tokens):
        return "".join([self.itos[t] for t in tokens if t in self.itos])
