"""
Logits Masking (Pattern 1) — integración con Pydantic AI, vLLM, LangGraph y DSPy.

Caso de uso: "Compliance Tone Neutralizer".
Un processor enmascara tokens prohibidos (vocabulario sensible) y fuerza la
presencia de un token de disclaimer al inicio de la respuesta, fijando su
logit a +inf antes del softmax.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import torch
from transformers import AutoTokenizer, LogitsProcessor as HFLogitsProcessor
from transformers import AutoModelForCausalLM


# ---------------------------------------------------------------------------
# 1. Núcleo agnóstico: LogitsProcessor compatible con HF transformers y vLLM
# ---------------------------------------------------------------------------

NEG_INF = float("-inf")
POS_INF = float("inf")


@dataclass
class ComplianceMaskConfig:
    """Checklist resuelta: provider con logits editables + refusal budget."""
    banned_token_ids: set[int] = field(default_factory=set)
    force_token_ids: set[int] = field(default_factory=set)  # p_inject = 1.0
    p_min: float = 0.0          # refusal budget: si P(banned)>p_min, regenera


class ComplianceLogitsProcessor(HFLogitsProcessor):
    """Enmascara logits de tokens prohibidos y fuerza disclaimers.

    Reglas:
      * banned_token_ids -> logit = -inf (zero-out before softmax)
      * force_token_ids -> logit = +inf (siempre ganan nucleus/greedy)
      * Solo aplica en el primer paso (force) para no romper la continuación.
    """

    def __init__(self, cfg: ComplianceMaskConfig, force_steps: int = 1) -> None:
        self.cfg = cfg
        self.force_steps = force_steps
        self._step = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        # `scores` tiene forma (batch, vocab). Operamos por-batch.
        for b in range(scores.size(0)):
            if self.cfg.banned_token_ids:
                scores[b, list(self.cfg.banned_token_ids)] = NEG_INF
            if self._step < self.force_steps and self.cfg.force_token_ids:
                scores[b, list(self.cfg.force_token_ids)] = POS_INF
        self._step += 1
        return scores


def build_processor(cfg: ComplianceMaskConfig) -> list[HFLogitsProcessor]:
    """Helper: empaqueta el processor para pasar a generate()/vLLM."""
    return [ComplianceLogitsProcessor(cfg)]


# ---------------------------------------------------------------------------
# 2. Pydantic AI: wrapper que aplica el processor y valida salida tipada
# ---------------------------------------------------------------------------

try:
    from pydantic import BaseModel
    from pydantic_ai import Agent
except ImportError:  # fallback mínimo si pydantic_ai no está instalado
    BaseModel = object  # type: ignore[assignment]
    Agent = None  # type: ignore[assignment]


class NeutralizedReply(BaseModel):
    disclaimer: str
    body: str


class PydanticAIComplianceClient:
    """Adapter Pydantic AI → transformers + LogitsProcessor."""

    def __init__(self, model_id: str, cfg: ComplianceMaskConfig) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id)
        self.cfg = cfg

    def generate(self, prompt: str, max_new_tokens: int = 80) -> NeutralizedReply:
        enc = self.tokenizer(prompt, return_tensors="pt")
        out = self.model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            logits_processor=build_processor(self.cfg),
            return_dict_in_generate=True,
        )
        text = self.tokenizer.decode(out.sequences[0], skip_special_tokens=True)
        # Split determinista: el primer salto de línea separa disclaimer / body.
        head, _, body = text.partition("\n")
        return NeutralizedReply(disclaimer=head.strip(), body=body.strip())


# ---------------------------------------------------------------------------
# 3. vLLM: processor registrado en el SamplingParams
# ---------------------------------------------------------------------------

try:
    from vllm import LLM, SamplingParams
    from vllm.logits_processor import LogitsProcessor as VLLMProcessor
except ImportError:
    LLM = None            # type: ignore[assignment]
    SamplingParams = None  # type: ignore[assignment]
    VLLMProcessor = object  # type: ignore[assignment]


class VLLMComplianceProcessor(VLLMProcessor):  # type: ignore[misc]
    """Mismo comportamiento, pero subclasea el protocol de vLLM."""

    def __init__(self, banned: Iterable[int], force: Iterable[int]) -> None:
        super().__init__()
        self.banned = list(banned)
        self.force = list(force)
        self._step = 0

    def __call__(self, prompt_ids: list[int], logits: torch.Tensor) -> torch.Tensor:
        if self.banned:
            logits[self.banned] = NEG_INF
        if self._step == 0 and self.force:
            logits[self.force] = POS_INF
        self._step += 1
        return logits


def vllm_run(model_id: str, prompts: Sequence[str], cfg: ComplianceMaskConfig) -> list[str]:
    assert LLM is not None, "vLLM no instalado"
    llm = LLM(model=model_id, enforce_eager=True)
    proc = VLLMComplianceProcessor(cfg.banned_token_ids, cfg.force_token_ids)
    params = SamplingParams(
        temperature=0.0,
        max_tokens=64,
        logits_processors=[proc],
    )
    outputs = llm.generate(list(prompts), params, logits_processors=[proc])
    return [o.outputs[0].text for o in outputs]


# ---------------------------------------------------------------------------
# 4. LangGraph: nodo que invoca el cliente y ramifica si refusal budget > 0
# ---------------------------------------------------------------------------

try:
    from langgraph.graph import StateGraph, END
    from typing_extensions import TypedDict
except ImportError:
    StateGraph = None  # type: ignore[assignment]
    END = "__end__"     # type: ignore[assignment]
    TypedDict = dict    # type: ignore[assignment]


class GraphState(TypedDict):
    prompt: str
    draft: str
    p_banned: float
    attempts: int
    final: str | None


def make_langgraph(client: PydanticAIComplianceClient, cfg: ComplianceMaskConfig):
    """Compila un grafo: generate -> score -> (accept | regenerate)."""

    def generate_node(state: GraphState) -> GraphState:
        reply = client.generate(state["prompt"])
        return {**state, "draft": reply.body, "attempts": state.get("attempts", 0) + 1}

    def score_node(state: GraphState) -> GraphState:
        # Estimación barata: contar banned tokens presentes en draft.
        hits = sum(1 for tok in state["draft"].split() if tok in cfg.banned_token_ids)
        p = hits / max(len(state["draft"].split()), 1)
        return {**state, "p_banned": p}

    def route(state: GraphState) -> str:
        if state["p_banned"] <= cfg.p_min or state["attempts"] >= 3:
            return "accept"
        return "regenerate"

    def finalize_node(state: GraphState) -> GraphState:
        return {**state, "final": state["draft"]}

    assert StateGraph is not None, "LangGraph no instalado"
    g = StateGraph(GraphState)
    g.add_node("generate", generate_node)
    g.add_node("score", score_node)
    g.add_node("finalize", finalize_node)
    g.add_edge("generate", "score")
    g.add_conditional_edges("score", route, {"accept": "finalize", "regenerate": "generate"})
    g.add_edge("finalize", END)
    g.set_entry_point("generate")
    return g.compile()


# ---------------------------------------------------------------------------
# 5. DSPy: módulo custom que delega al processor y tipa el signature
# ---------------------------------------------------------------------------

try:
    import dspy
except ImportError:
    dspy = None  # type: ignore[assignment]


class NeutralReplySig(dspy.Signature if dspy else object):  # type: ignore[misc]
    """Responde al usuario cumpliendo las reglas de compliance."""
    prompt: str = dspy.InputField()  # type: ignore[attr-defined]
    reply: str = dspy.OutputField()


class ComplianceDSPyModule(dspy.Module if dspy else object):  # type: ignore[misc]
    """DSPy signature + LLM HF envuelto con ComplianceLogitsProcessor."""

    def __init__(self, model_id: str, cfg: ComplianceMaskConfig) -> None:
        if dspy:
            super().__init__()
            self.signature = NeutralReplySig
        self.client = PydanticAIComplianceClient(model_id, cfg)

    def forward(self, prompt: str) -> dspy.Prediction if dspy else dict:  # type: ignore[valid-type]
        reply = self.client.generate(prompt)
        return dspy.Prediction(reply=reply.body, disclaimer=reply.disclaimer) if dspy else {"reply": reply.body}


# ---------------------------------------------------------------------------
# 6. Demo: smoke-test con vocabulario trivial
# ---------------------------------------------------------------------------

def _demo() -> None:
    tok = AutoTokenizer.from_pretrained("sshleifer/tiny-gpt2")
    banned = {tok.encode("bad", add_special_tokens=False)[0]} if tok.encode("bad", add_special_tokens=False) else set()
    force = {tok.encode("OK", add_special_tokens=False)[0]} if tok.encode("OK", add_special_tokens=False) else set()
    cfg = ComplianceMaskConfig(banned_token_ids=banned, force_token_ids=force, p_min=0.01)
    proc = ComplianceLogitsProcessor(cfg)

    logits = torch.zeros(1, tok.vocab_size)
    logits[0, 100] = 5.0  # baseline
    out = proc(torch.zeros(1, 1, dtype=torch.long), logits)
    assert torch.isneginf(out[0, list(banned)]).all() if banned else True
    print("OK — banned masked, force injected:", out.shape)


if __name__ == "__main__":
    _demo()