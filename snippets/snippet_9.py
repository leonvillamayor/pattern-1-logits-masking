class KeywordLogitsProcessor(LogitsProcessor):
    def __call__(self, input_ids, scores):
        text = self.tokenizer.decode(input_ids[0, -self.chunk:])
        pos = sum(text.count(w) for w in self.positive_keywords)
        neg = sum(text.count(w) for w in self.banned_keywords)
        for tok_id, tok in self.vocab.items():
            if tok in self.banned_words:
                scores[:, tok_id] = -float("inf")
            if tok in self.positive_neighbors:
                scores[:, tok_id] += 0.5 * pos
        return scores