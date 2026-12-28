import torch
import torch.nn as nn
from torch.nn import functional as F
from gpt import *

setup("tiny.txt")
    
model = GPT()
m = model.to(device)

# optimize and train
optimizer = torch.optim.AdamW(m.parameters(), lr=learning_rate)

for iter in range(max_iters):
    if iter%eval_interval == 0:
        losses = estimate_loss(model)
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    xb, yb = get_batch('train')

    logits, loss = m(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

torch.save({
    'model': model.state_dict(),
    'chars': chars,
    'config': {'n_embd': n_embd, 'n_head': n_head, 'n_layer': n_layer,
               'block_size': block_size, 'dropout': dropout},
}, 'model.pt')

idx = torch.zeros((1,1), dtype=torch.long, device=device)