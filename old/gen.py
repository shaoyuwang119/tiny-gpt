import torch
import torch.nn as nn
from torch.nn import functional as F
from gpt import *

device = 'cuda' if torch.cuda.is_available() else 'cpu'
ckpt = torch.load('model.pt', map_location=device)

# settings and vocabulary from training
config = ckpt['config']
n_embd = config['n_embd']
n_head = config['n_head']
n_layer = config['n_layer']
block_size = config['block_size']
dropout = config['dropout']

chars = ckpt['chars']
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])


model = GPT().to(device)
model.load_state_dict(ckpt['model'])
model.eval()

prompt = input("Prompt: ") or "\n"
idx = torch.tensor([encode(prompt)], dtype=torch.long, device=device)

with torch.no_grad():
    out = model.generate(idx, max_new_tokens=500, temp=0.7)
    
# print(decode(out[0].tolist()))