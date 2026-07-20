metrics = {
    "success_rate":  successes / attempts,        # éxito del processor
    "refusal_rate":  refusals / attempts,         # dead-end del §6
    "p99_latency_ms": ...,                        # mide la cola geométrica
    "cosine_sim":    embed(orig) · embed(out),    # eval barata estilo §5
}