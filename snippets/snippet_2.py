class LogitsProcessor:
    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        # `scores` son logits crudos (batch x vocab)
        # Devuelve logits modulados
        ...