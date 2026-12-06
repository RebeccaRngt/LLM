import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import time

SEED = 1  # TODO
torch.manual_seed(SEED)

model = GPT2LMHeadModel.from_pretrained("gpt2")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

prompt = "The future of artificial intelligence is"
inputs = tokenizer(prompt, return_tensors="pt")


outputs = model.generate(
    **inputs,
    max_length=50,
)

text = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(text)


def generate_once(seed):
    torch.manual_seed(seed)
    out = model.generate(
        **inputs,
        max_length=50,
        do_sample=True,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        repetition_penalty=2.0,
    )
    return tokenizer.decode(out[0], skip_special_tokens=True)

for s in [1, 2, 3, 4, 5]:
    print("SEED", s)
    print(generate_once(s))
    print("-" * 40)
    

def generate_temperature(seed, temp):
    torch.manual_seed(seed)
    out = model.generate(
        **inputs,
        max_length=50,
        do_sample=True,
        temperature=temp,
        top_k=50,
        top_p=0.95,
        repetition_penalty=2.0,
    )
    return tokenizer.decode(out[0], skip_special_tokens=True)

for temp in [0.1, 2.0]:
    for s in [1, 2, 3, 4, 5]:
        print("SEED", s , "- TEMPERATURE" , temp)
        print(generate_temperature(s, temp))
        print("-" * 40)

for beams in [5, 10, 20]:
    start = time.time()

    out_beam = model.generate(
    **inputs,
    max_length=50,
    num_beams=beams,
    early_stopping=True
    )
    
    elapsed = time.time() - start
    txt_beam = tokenizer.decode(out_beam[0], skip_special_tokens=True)
    print(f"\nBEAMS = {beams}")
    print(f"Temps de génération: {elapsed:.3f} secondes")
    print(txt_beam)