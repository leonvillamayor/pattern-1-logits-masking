"""
Pattern 1 — Logits Masking: Caso 1 (Vocabulary biasing para e-commerce)
======================================================================

Idea: construir un LogitsProcessor que promueva tokens "positivos" de
marketing y suprima tokens "negativos" durante la generación con un
modelo causal de Hugging Face Transformers.

Requisitos:
    pip install transformers torch
"""

from __future__ import annotations

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessor,
    LogitsProcessorList,
    GenerationConfig,
)


# ---------------------------------------------------------------------------
# 1. Vocabulario controlado
# ---------------------------------------------------------------------------
POSITIVE_WORDS = [
    "premium", "exclusivo", "garantizado", "excelente",
    "increíble", "destacado", "recomendado", "popular",
]
NEGATIVE_WORDS = [
    "barato", "defectuoso", "rechazado", "mediocre",
    "terrible", "horrible", "pésimo", "basura",
]

POSITIVE_BOOST = 3.0   # se suma a los logits de tokens positivos
NEGATIVE_PENALTY = -5.0  # se suma a los logits de tokens negativos


# ---------------------------------------------------------------------------
# 2. LogitsProcessor personalizado
# ---------------------------------------------------------------------------
class VocabularyBiasLogitsProcessor(LogitsProcessor):
    """Sesga el muestreo hacia un vocabulario positivo y aleja de uno negativo."""

    def __init__(
        self,
        positive_token_ids: list[int],
        negative_token_ids: list[int],
        positive_boost: float = POSITIVE_BOOST,
        negative_penalty: float = NEGATIVE_PENALTY,
    ) -> None:
        self.positive_token_ids = torch.tensor(sorted(set(positive_token_ids)), dtype=torch.long)
        self.negative_token_ids = torch.tensor(sorted(set(negative_token_ids)), dtype=torch.long)
        self.positive_boost = positive_boost
        self.negative_penalty = negative_penalty

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        # `scores` tiene forma (batch_size, vocab_size). Trabajamos de forma
        # vectorizada sobre todo el batch.
        scores[:, self.positive_token_ids] += self.positive_boost
        scores[:, self.negative_token_ids] += self.negative_penalty
        return scores


def words_to_token_ids(tokenizer: AutoTokenizer, words: list[str]) -> list[int]:
    """Convierte palabras a IDs de token. Si la palabra produce varios
    sub-tokens, conservamos el primero (el más representativo)."""
    ids: list[int] = []
    for word in words:
        # add_special_tokens=False evita BOS/EOS; strip de espacios.
        toks = tokenizer.encode(" " + word, add_special_tokens=False)
        if toks:
            ids.append(toks[0])
    return ids


# ---------------------------------------------------------------------------
# 3. Generación comparada (con/sin bias)
# ---------------------------------------------------------------------------
def generate_with_bias(
    model_id: str = "gpt2",
    prompt: str = "Este producto es",
    max_new_tokens: int = 25,
) -> tuple[str, str]:
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_id)
    model.eval()

    pos_ids = words_to_token_ids(tokenizer, POSITIVE_WORDS)
    neg_ids = words_to_token_ids(tokenizer, NEGATIVE_WORDS)

    bias_processor = VocabularyBiasLogitsProcessor(
        positive_token_ids=pos_ids,
        negative_token_ids=neg_ids,
    )

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids

    gen_cfg = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=True,
        top_p=0.9,
        temperature=0.8,
        pad_token_id=tokenizer.pad_token_id,
        # Importante: pedimos logprobs para diagnóstico (opcional).
        output_scores=True,
        return_dict_in_generate=True,
    )

    # --- Generación SIN bias (baseline) ---
    with torch.no_grad():
        out_neutral = model.generate(
            input_ids,
            generation_config=gen_cfg,
            logits_processor=None,
        )
    text_neutral = tokenizer.decode(out_neutral.sequences[0], skip_special_tokens=True)

    # --- Generación CON bias ---
    with torch.no_grad():
        out_biased = model.generate(
            input_ids,
            generation_config=gen_cfg,
            logits_processor=LogitsProcessorList([bias_processor]),
        )
    text_biased = tokenizer.decode(out_biased.sequences[0], skip_special_tokens=True)

    return text_neutral, text_biased


# ---------------------------------------------------------------------------
# 4. Demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    neutral, biased = generate_with_bias()
    print("=" * 70)
    print("NEUTRO  :", neutral)
    print("CON BIAS:", biased)
    print("=" * 70)