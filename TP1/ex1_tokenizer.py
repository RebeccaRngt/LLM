from transformers import GPT2Tokenizer

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
phrase = "Artificial intelligence is metamorphosing the world!"

# TODO: tokeniser la phrase
tokens = tokenizer.tokenize(phrase)

print(tokens)


# TODO: obtenir les IDs
token_ids = tokenizer.encode(phrase)
print("Token IDs:", token_ids)

print("Détails par token:")
for tid in token_ids:
    # TODO: décoder un seul token id
    txt = tokenizer.decode([tid])
    print(tid, repr(txt))
    



phrase2 = "GPT models use BPE tokenization to process unusual words like antidisestablishmentarianism."

tokens2 = tokenizer.tokenize(phrase2)
print(tokens2)

# TODO: extraire uniquement les tokens correspondant au mot long (optionnel mais recommandé)
subtokens_mot = tokenizer.tokenize(" antidisestablishmentarianism")
print("Sous-tokens du mot antidisestablishmentarianism : ", subtokens_mot)
# TODO: compter le nombre de sous-tokens
nb_subtokens = len(subtokens_mot)
print("Nombre de sous-tokens :", nb_subtokens)
