from transformers import pipeline

pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)

out = pipe(
    prompt,
    max_new_tokens=64,
    num_beams=8,
    logits_processor=[ReglaLogitsProcessor(tokenizer)],
    do_sample=False,
    early_stopping=True,
)