"""
Pattern 1: Logits Masking — Mecánica interna (logit vs logprob, -inf masking).

Demuestra:
  1. Cómo obtener logits crudos del modelo.
  2. Cómo se convierten en logprobs vía log_softmax.
  3. Por qué -inf (no -1e9, no 0) es la ÚNICA operación correcta para
     vetar un token: pone p=0 sin alterar la distribución restante.
  4. Implementación con `LogitsProcessor` de 🤗 Transformers.

Requisitos:
  pip install "transformers>=4.40" torch
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor


# ---------------------------------------------------------------------------
# 1. Vocabulario de juguete: solo permitimos generar dígitos y '+' o '='.
# ---------------------------------------------------------------------------
ALLOWED_CHARS: set[str] = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "+", "="}
BANNED_EXAMPLE: set[str] = {"a", "e", "i", "o", "u"}  # vocales -> las vetamos


def _char_token_ids(tokenizer, chars: Sequence[str]) -> list[int]:
    """Resuelve el token_id para cada carácter inicial de palabra.

    Muchos tokenizadores (BPE/SentencePiece) no tienen tokens 1-a-1 con
    caracteres; usamos el primer token de cada string como aproximación
    didáctica y avisamos si falta alguno.
    """
    ids: list[int] = []
    missing: list[str] = []
    for ch in chars:
        # `add_special_tokens=False` evita BOS/EOS y respeta espacios.
        tok = tokenizer.encode(ch, add_special_tokens=False)
        if not tok:
            missing.append(ch)
            continue
        ids.append(tok[0])
    if missing:
        print(f"[aviso] tokenizer no tiene entrada limpia para: {missing}")
    return ids


# ---------------------------------------------------------------------------
# 2. LogitsProcessor que veta tokens poniendo su logit a -inf.
# ---------------------------------------------------------------------------
@dataclass
class CharacterMaskProcessor(LogitsProcessor):
    """Veta cualquier token cuyo primer carácter NO esté en `allowed_chars`.

    Implementa la regla canónica de Logits Masking:
        scores[:, banned_ids] = -inf
    """

    banned_token_ids: list[int]
    allowed_first_chars: set[str]
    tokenizer: object  # AutoTokenizer (evitamos import circular en type hint)

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        # `scores` tiene forma [batch, vocab_size]; operamos in-place.
        if scores.dim() != 2:
            raise ValueError(f"Se esperaba scores 2D, получил {scores.shape}")
        scores[:, self.banned_token_ids] = float("-inf")
        return scores


# ---------------------------------------------------------------------------
# 3. Comparativa numérica: ¿qué pasa si en vez de -inf usamos -1e9 o 0?
# ---------------------------------------------------------------------------
def compare_masking_strategies(logits: torch.Tensor, banned_idx: int) -> None:
    """Muestra cómo cambia la distribución tras tres formas de 'vetar' un token."""
    print("\n--- Comparativa de estrategias de masking (token vetado idx=", banned_idx, ") ---")

    for label, masked in [
        ("original",        logits.clone()),
        ("mask = -inf",     logits.clone()),
        ("mask = -1e9",     logits.clone()),
        ("mask = 0",        logits.clone()),
        ("mask = -100.0",   logits.clone()),
    ]:
        if "mask" in label:
            masked[banned_idx] = {
                "mask = -inf": float("-inf"),
                "mask = -1e9": -1e9,
                "mask = 0": 0.0,
                "mask = -100.0": -100.0,
            }[label]

        # log_softmax -> log-probabilidades; exp -> probabilidades.
        log_probs = torch.log_softmax(masked, dim=-1)
        probs = log_probs.exp()

        p_banned = probs[banned_idx].item()
        p_sum_rest = (probs.sum() - p_banned).item()
        max_p, max_idx = probs.max(dim=-1)

        print(
            f"{label:<18} p(vetado)={p_banned: .3e}  "
            f"Σp(resto)={p_sum_rest: .6f}  "
            f"argmax={max_idx.item()} (p={max_p.item():.3f})"
        )


# ---------------------------------------------------------------------------
# 4. Demo end-to-end con un modelo pequeño (CPU-friendly).
# ---------------------------------------------------------------------------
def main() -> None:
    model_id = "distilgpt2"  # ~80 MB; suficiente para CPU.
    print(f"Cargando {model_id}…")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id)
    except Exception as exc:  # sin red, sin espacio en disco, etc.
        raise SystemExit(
            f"No se pudo cargar el modelo '{model_id}'. "
            f"¿Tienes conexión a huggingface.co? Detalle: {exc}"
        ) from exc

    # 4.1 Inspección de logits crudos para un prompt concreto.
    prompt = "1 + 1"
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        out = model(**inputs)

    logits = out.logits[0, -1]  # logits del siguiente token, forma [vocab_size]
    print(f"\nlogits.shape = {tuple(logits.shape)}")
    print(f"logits.dtype = {logits.dtype}")
    print(f"logits.min/max = {logits.min().item():.2f} / {logits.max().item():.2f}")

    # 4.2 Conversión a log-probabilidades: estable numéricamente.
    log_probs = torch.log_softmax(logits, dim=-1)
    probs = log_probs.exp()

    # logprob != logit: el logit es la puntuación cruda;
    # el logprob es log(P(token)) tras softmax sobre TODO el vocabulario.
    top5 = torch.topk(probs, k=5)
    print("\nTop-5 tokens por probabilidad (sin máscara):")
    for p, idx in zip(top5.values.tolist(), top5.indices.tolist()):
        tok_str = tokenizer.decode([idx])
        print(f"  p={p:.4f}  logp={math.log(p):.3f}  token={idx!r} ({tok_str!r})")

    # 4.3 Comparativa numérica de estrategias de masking.
    banned_example_idx = int(top5.indices[0].item())  # vetamos el token más probable
    compare_masking_strategies(logits, banned_example_idx)

    # 4.4 Generación REAL aplicando el mask con LogitsProcessor.
    banned_ids = _char_token_ids(tokenizer, sorted(BANNED_EXAMPLE))
    print(f"\nIDs vetados (vocales): {banned_ids[:5]}… ({len(banned_ids)} total)")

    processor = CharacterMaskProcessor(
        banned_token_ids=banned_ids,
        allowed_first_chars=ALLOWED_CHARS | BANNED_EXAMPLE,  # placeholder, no se usa aquí
        tokenizer=tokenizer,
    )

    print("\n--- Generación SIN máscara (baseline) ---")
    gen_base = model.generate(
        **inputs,
        max_new_tokens=15,
        do_sample=False,            # greedy para que la comparación sea determinista
        pad_token_id=tokenizer.eos_token_id,
    )
    print(tokenizer.decode(gen_base[0], skip_special_tokens=True))

    print("\n--- Generación CON Logits Masking (vocales vetadas) ---")
    gen_masked = model.generate(
        **inputs,
        max_new_tokens=15,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
        logits_processor=[processor],
    )
    print(tokenizer.decode(gen_masked[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()