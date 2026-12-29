import torch
import torch.nn as nn
from torch.nn import functional as F
import time
import math


class Head(nn.Module):
    """One attention head."""
    tril: torch.Tensor

    def __init__(self, n_embd, head_size, block_size, dropout):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)

        # i genuienly have 0 clue how this works
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout.p if self.training else 0.0)

        return out


class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        head_size = n_embd // n_head
        self.heads = nn.ModuleList(
            [Head(n_embd, head_size, block_size, dropout) for _ in range(n_head)]
        )
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.sa = MultiHeadAttention(n_embd, n_head, block_size, dropout)
        self.ffwd = FeedForward(n_embd, dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPT(nn.Module):
    """
        A GPT model:
        model = GPT.from_file('tiny.txt', n_embd=384, n_head=6)   # new model
        model.fit('tiny.txt', max_iters=5000)                     # train it
        model.save('model.pt')

        model = GPT.load('model.pt')                              # saved model
        model.generate('Hello', max_new_tokens=500, temp=0.8)
    """

    def __init__(self, chars, n_embd=384, n_head=6, n_layer=6, block_size=256, dropout=0.2):
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError(f"n_embd ({n_embd}) must be divisible by n_head ({n_head})")

        # vocabulary
        self.chars = list(chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}
        vocab_size = len(self.chars)

        self.loss = {'train': None, 'val': None}

        # settings for save()
        self.block_size = block_size
        self.config = {'n_embd': n_embd, 'n_head': n_head, 'n_layer': n_layer,
                       'block_size': block_size, 'dropout': dropout}

        # layers
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    # ---------- creating, saving, loading ----------

    @classmethod
    def from_file(cls, path, seed=1337, device=None, **config):
        """Make a new, untrained model whose vocabulary comes from a text file."""
        with open(path, 'r', encoding='utf-8') as f:
            chars = sorted(set(f.read()))
        torch.manual_seed(seed)
        return cls(chars, **config).to(device or default_device())

    def save(self, path):
        torch.save({
            'model': self.state_dict(),
            'chars': self.chars,
            'config': self.config,
            'loss' : self.loss,
            }, path)

    @classmethod
    def load(cls, path, device=None):
        """Load a model made by save()."""
        device = device or default_device()
        ckpt = torch.load(path, map_location=device)
        model = cls(ckpt['chars'], **ckpt['config']).to(device)
        model.loss = ckpt.get('loss', {'train': None, 'val': None})
        model.load_state_dict(ckpt['model'])
        model.eval()
        return model

    # ---------- text <-> tokens ----------

    @property
    def device(self):
        return self.lm_head.weight.device

    def encode(self, text):
        unknown = sorted(set(text) - set(self.chars))
        if unknown:
            raise ValueError(f"These characters aren't in the model's vocabulary: {unknown}")
        return [self.stoi[c] for c in text]

    def decode(self, tokens):
        return ''.join([self.itos[i] for i in tokens])

    # ---------- the network ----------

    def forward(self, idx, targets=None):
        B, T = idx.shape

        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)
            # for each t of B*T, cross_entropy() calculates:
            # Loss_t = -ln(e^z_tgt / sum e^z_j for every token j in C)
            # takes the average of all Loss_t

        return logits, loss

    # ---------- training ----------

    def print_details(self, pretrain=False, batch_size=0, max_iters=0, text_size=0, 
                      max_lr=0., min_lr=0., eval_interval=0, eval_iters=0, warmup=0):
        n_params = sum(p.numel() for p in self.parameters())
        train_tokens = text_size
        tokens_per_step = batch_size * self.block_size
        total_tokens = tokens_per_step * max_iters

        print(f"MODEL DETAILS")
        print(f"parameters:  {n_params:,}")
        print(f"loss:        train={self.loss['train']}, val={self.loss['val']}")
        for k, v in self.config.items():
            print(f"{k}:  {v}")
        print()

        if pretrain:
            print("TRAINING DETAILS")
            print(f"batch size:  {batch_size}")
            print(f"eval iters:  {eval_iters}")
            print(f"max iters:   {max_iters}")
            print(f"min,max lr:  {min_lr}, {max_lr}")
            print(f"warmup:      {warmup}")
            print()
            print(f"training tokens: {train_tokens:,}")
            print(f"tokens per step: {tokens_per_step:,}")
            print(f"tokens in run:   {total_tokens:,}")
            print(f"epochs:          {total_tokens / train_tokens:.1f}")
            print(f"compute:         {6 * n_params * total_tokens:.2e} operations")
            print()

    def get_lr(self, step, max_iters, max_lr=1e-3, min_lr=1e-4, warmup=400):
        if step < warmup:
            return max_lr * (step + 1) / warmup
        progress = (step - warmup) / max(1, max_iters - warmup)
        return min_lr + 0.5 * (max_lr - min_lr)*(1 + math.cos(progress*math.pi))

    def _get_batch(self, data, batch_size):
        ix = torch.randint(len(data) - self.block_size, (batch_size,))
        x = torch.stack([data[i:i+self.block_size] for i in ix])
        y = torch.stack([data[i+1:i+self.block_size+1] for i in ix])
        return x.to(self.device), y.to(self.device)

    @torch.no_grad()
    def _estimate_loss(self, splits, batch_size, eval_iters):
        out = {}
        self.eval()
        for name, data in splits.items():
            losses = torch.zeros(eval_iters)
            for k in range(eval_iters):
                X, Y = self._get_batch(data, batch_size)
                _, loss = self(X, Y)
                losses[k] = loss.item()
            out[name] = losses.mean().item()
        self.train()
        return out

    def fit(self, path, max_iters=5000, batch_size=64, max_lr=1e-3,
            min_lr=1e-4, eval_interval=500, eval_iters=20, warmup=400):
        
        start_ts = time.time()
        # last 10% of data held as validation tests
        with open(path, 'r', encoding='utf-8') as f:
            data = torch.tensor(self.encode(f.read()), dtype=torch.long)
        n = int(0.9 * len(data))
        splits = {'train': data[:n], 'val': data[n:]}
        if len(splits['val']) <= self.block_size:
            raise ValueError(f"{path} is too short for block_size={self.block_size}")

        use_amp = self.device.type == 'cuda'
        scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

        optimizer = torch.optim.AdamW(self.parameters(), lr=max_lr)

        prev_ts = time.time()

        self.print_details(True, batch_size, max_iters, n, max_lr, min_lr,
                           eval_interval, eval_interval, warmup)

        self.train()
        for step in range(max_iters + 1):
            # update lr
            lr = self.get_lr(step, max_iters, max_lr=max_lr, min_lr=min_lr, warmup=warmup)
            for group in optimizer.param_groups:
                group['lr'] = lr

            # check eval interval
            if step % eval_interval == 0 or step == max_iters:
                cur_ts = time.time()
                losses = self._estimate_loss(splits, batch_size, eval_iters)
                print(f"step {step}: train loss {losses['train']:.4f}, "
                      f"val loss {losses['val']:.4f},", 
                      f"lr = {lr:.{3}g}\n",
                      f"        avg period {(cur_ts-prev_ts)/eval_interval:.3f} s,", 
                      f"since start {(time.time() - start_ts):.1f} s",
                      flush=True)
                self.loss = losses
                prev_ts = time.time()
            if step == max_iters:
                break


            xb, yb = self._get_batch(splits['train'], batch_size)

            with torch.autocast(self.device.type, dtype=torch.float16):
                _, loss = self(xb, yb) 
            # loss is stored as f32 but matrix operations are done in f16
            # f16 matmul steps are saved so the backward() run will also perform matmul in f16

            optimizer.zero_grad(set_to_none=True) # sets gradients to 0
            scaler.scale(loss).backward() # scales up loss and then calculates gradients
            # scaling gradients is necessary to prevent it from rounding to 0
            scaler.unscale_(optimizer) # unscales gradients back to normal
            nn.utils.clip_grad_norm_(self.parameters(), 1.0) # prevent exploding gradients
            scaler.step(optimizer)
            scaler.update()

        self.eval()
        print()

    # ---------- generating ----------

    @torch.no_grad()
    def generate(self, prompt='\n', max_new_tokens=500, temp=1.0, stream=True, topk=10):
        """Continue the prompt. Returns the text, and prints it live if stream=True."""
        self.eval()
        idx = torch.tensor([self.encode(prompt)], dtype=torch.long, device=self.device)
        if stream:
            print(prompt, end='', flush=True)

        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temp
            v, _ = torch.topk(logits, topk)
            logits[logits < v[:, [-1]]] = float('-inf')
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
            if stream:
                print(self.decode([idx_next.item()]), end='', flush=True)

        if stream:
            print()
        return self.decode(idx[0].tolist())


def default_device():
    return 'cuda' if torch.cuda.is_available() else 'cpu'
