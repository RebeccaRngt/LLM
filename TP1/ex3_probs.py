import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import math
import torch

model = GPT2LMHeadModel.from_pretrained("gpt2")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

phrase = "Artificial intelligence is fascinating."
inputs = tokenizer(phrase, return_tensors="pt")

with torch.no_grad():
    outputs = model(**inputs)
    logits = outputs.logits  # (1, seq_len, vocab)

# TODO: convertir en probabilités (softmax)
probs = torch.softmax(logits, dim=-1)

# On affiche P(token_t | tokens_) pour t>=1
input_ids = inputs["input_ids"][0]
for t in range(1, len(input_ids)):
    tok_id = input_ids[t].item()
    p = probs[0, t-1, tok_id].item()
    tok_txt = tokenizer.decode([tok_id])
    print(t, repr(tok_txt), f"{p:.3e}")
    
log_probs = torch.log_softmax(logits, dim=-1)
input_ids = inputs["input_ids"][0]

total_logp = 0.0
n = 0

for t in range(1, len(input_ids)):
    tok_id = input_ids[t].item()
    lp = log_probs[0, t-1, tok_id].item()
    total_logp += lp
    n += 1

avg_neg_logp = - total_logp / n
ppl = math.exp(avg_neg_logp)

print(phrase)
print("total_logp:", total_logp)
print("avg_neg_logp:", avg_neg_logp)
print("perplexity:", ppl)





phrase_2 = "Artificial fascinating intelligence is."
inputs_2 = tokenizer(phrase_2, return_tensors="pt")

with torch.no_grad():
    outputs_2 = model(**inputs_2)
    logits_2 = outputs_2.logits  # (1, seq_len, vocab)
    
log_probs_2 = torch.log_softmax(logits_2, dim=-1)
input_ids_2 = inputs_2["input_ids"][0]

total_logp_2 = 0.0
n_2 = 0

for t in range(1, len(input_ids_2)):
    tok_id_2 = input_ids_2[t].item()
    lp_2 = log_probs_2[0, t-1, tok_id_2].item()
    total_logp_2 += lp_2
    n_2 += 1

avg_neg_logp_2 = - total_logp_2 / n_2
ppl_2 = math.exp(avg_neg_logp_2)

print(phrase_2)
print("perplexity:", ppl_2)




phrase_3 = "L'intelligence artificielle est fascinante."
inputs_3 = tokenizer(phrase_3, return_tensors="pt")

with torch.no_grad():
    outputs_3 = model(**inputs_3)
    logits_3 = outputs_3.logits  # (1, seq_len, vocab)
    
log_probs_3 = torch.log_softmax(logits_3, dim=-1)
input_ids_3 = inputs_3["input_ids"][0]

total_logp_3 = 0.0
n_3 = 0

for t in range(1, len(input_ids_3)):
    tok_id_3 = input_ids_3[t].item()
    lp_3 = log_probs_3[0, t-1, tok_id_3].item()
    total_logp_3 += lp_3
    n_3 += 1

avg_neg_logp_3 = - total_logp_3 / n_3
ppl_3 = math.exp(avg_neg_logp_3)

print(phrase_3)
print("perplexity:", ppl_3)


prefix = "Artificial intelligence is"
inp = tokenizer(prefix, return_tensors="pt")

with torch.no_grad():
    out = model(**inp)
    logits2 = out.logits  # (1, seq_len, vocab)

# TODO: récupérer la distribution pour le prochain token (dernier pas de temps)
last_logits = logits2[0, -1, :]
last_probs = torch.softmax(last_logits, dim=-1)

topk = 10
vals, idx = torch.topk(last_probs, k=topk)

for p, tid in zip(vals.tolist(), idx.tolist()):
    print(repr(tokenizer.decode([tid])), f"{p:.3e}")