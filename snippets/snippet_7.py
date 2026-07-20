import torch

generated = input_ids
state = None  # estado de la regla: letras usadas, contador, etc.

for step in range(max_steps):
    bloque = model.generate(
        generated,
        max_new_tokens=16,
        do_sample=True,
        temperature=0.9,
        logits_processor=[ReglaLogitsProcessor(tokenizer, state=state)],
        pad_token_id=tokenizer.eos_token_id,
    )
    nuevos = bloque[:, generated.shape[1]:]
    texto_bloque = tokenizer.decode(nuevos[0])

    if regla_valida(texto_bloque):
        generated = bloque
        state = actualizar_state(state, texto_bloque)
        if stop_string in texto_bloque:
            break
    else:
        # backtracking: descartar el bloque y mantener lo anterior
        state = reinitialize_from(generated)