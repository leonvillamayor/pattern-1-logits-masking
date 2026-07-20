state = {
    "input_ids": tokenizer(prompt, return_tensors="pt").to("cuda"),
    "history": [],
}

while not done:
    chunk = pipe.model.generate(
        **state["input_ids"],
        max_new_tokens=16,
        do_sample=False,
        logits_processor=KeywordMaskingProcessor(state["history"]),
        stopping_criteria=StopOnString(stop),
    )
    new_text = tokenizer.decode(chunk[0, state["input_ids"]["input_ids"].shape[-1]:])
    if regla_valida(new_text, state["history"]):
        state["history"].append(new_text)
        state["input_ids"] = {"input_ids": torch.cat(
            [state["input_ids"]["input_ids"], chunk[:, state["input_ids"]["input_ids"].shape[-1]:]],
            dim=-1
        )}
        if es_stop_string(new_text): done = True
    else:
        # backtracking — ver siguiente sección
        ...