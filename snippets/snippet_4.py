from transformers import LogitsProcessor

class ReglaLogitsProcessor(LogitsProcessor):
    def __init__(self, tokenizer, **kwargs):
        self.tokenizer = tokenizer
        # ... parámetros de la regla ...

    def __call__(self, input_ids, scores):
        # 1. Decodificar el contexto a texto si la regla es semántica
        texto = self.tokenizer.decode(input_ids[0])
        # 2. Calcular la máscara de tokens vetados
        mask = self._calcular_vetados(texto, scores)
        # 3. Aplicar la máscara sobre los logits
        scores[mask] = float("-inf")
        return scores