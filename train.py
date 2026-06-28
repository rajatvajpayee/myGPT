
# Embeddings 
from secrets import token_bytes
from turtle import forward

from requests import head
import torch
import torch.nn as nn 
from torch.nn import functional as F
torch.manual_seed(1337)
import matplotlib.pyplot as plt
from tqdm import tqdm 


block_size = 8 
batch_size = 256
n_epochs = 3000
lr= 3e-4
n_embed = 128
n_heads= 4
n_layers = 6
dropout = 0.2

device = 'mps' if torch.backends.mps.is_available() else 'cpu'
print(f"Using Device : {device}")
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)

stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s] # encoder: take a string, output a list of integers
decode = lambda l: ''.join([itos[i] for i in l]) # decoder: take a list of integers, output a string

data = torch.tensor(encode(text), dtype = torch.long)

n_train = int(0.9* len(data))
train = data[:n_train]
test  = data[n_train:]

def get_batch(split):
    data = train if split=='train' else test
    ix = torch.randint(len(data)-block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1: i+block_size + 1] for i in ix])

    return x,y

class FFN(nn.Module):
    def __init__(self, n_embed):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embed,4*n_embed),
            nn.ReLU(),
            nn.Linear(4*n_embed,n_embed),
            nn.Dropout(dropout),
        )
    def forward(self,x):
        return self.net(x)

class Head(nn.Module):
    """Single head of self attention"""
    def __init__(self, head_size, vocab_size=vocab_size, n_embed=n_embed):
        super().__init__()
        self.key = nn.Linear(n_embed,head_size,bias=False)
        self.value = nn.Linear(n_embed,head_size,bias=False)
        self.query = nn.Linear(n_embed,head_size,bias=False)
        self.W0 = nn.Linear(head_size, n_embed)
        self.do = nn.Dropout(dropout)

    def forward(self,x):
        B,T,C = x.shape
        k = self.key(x)
        v = self.value(x)
        q = self.query(x)

        wei = (C ** -0.5) * (q @ k.transpose(-2,-1))
        tril = torch.tril(torch.ones(T,T)).to(device)
        wei = torch.masked_fill(wei, tril==0, float('-inf')).to(device)
        wei = F.softmax(wei, dim = -1)
        wei = self.do(wei)
        attn = wei @ v # B,T,head_size
        # out = self.W0(attn) #B, T, vocab_size
        return attn 

class MultiHeadAttention(nn.Module):
    def __init__(self,num_heads, head_size):
        super().__init__()
        self.mheads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.projection = nn.Linear(n_embed, n_embed)
        self.do = nn.Dropout(dropout)

    def forward(self,x):
        out =  torch.cat ([
            h(x) for h in self.mheads
        ], dim = -1) # B,T,n_embed
        out = self.projection(out)
        out = self.do(out)
        return out


class Block(nn.Module):
    def __init__(self, n_embeds, n_heads):
        super().__init__()
        head_size = n_embeds//n_heads
        self.sa = MultiHeadAttention(n_heads, head_size)
        self.ffwd = FFN(n_embed)
        self.ln1 = nn.LayerNorm(n_embed)
        self.ln2 = nn.LayerNorm(n_embed)

    def forward(self,x ):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x 

class BigramLangugageModel(nn.Module):
    def __init__(self, n_embed, vocab_size=vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embed)
        self.position_embeddings = nn.Embedding(block_size, n_embed)
        # self.head = Head(n_embed)
        self.head = MultiHeadAttention(4, n_embed//4)
        self.lm_head = nn.Linear(n_embed, vocab_size)
        self.ffwd = FFN(n_embed)
        # self.block = nn.Sequential(
        #     Block(n_embed, n_heads = 4),
        #     Block(n_embed, n_heads = 4),
        #     Block(n_embed, n_heads = 4),
        # )
        self.block = nn.Sequential(*[Block(n_embed, n_heads) for _ in range(n_layers)])
        self.last_ln = nn.LayerNorm(n_embed)

    def forward(self, idx, target=None):
        B,T = idx.shape 
        poss = torch.arange(T, device=idx.device)
        tokens = self.token_embedding_table(idx) # 
        pos = self.position_embeddings(poss)
        z = tokens + pos
        z = self.block(z)
        z = self.last_ln(z)
        logits = self.lm_head(z)
        if target is None:
            loss = None 
        else:
            B,T,C = logits.shape 
            logits = logits.view(B*T, C)
            targets = target.view(B*T)
            loss = F.cross_entropy(logits,targets)
        return logits,loss

    def generate(self, idx, max_new_tokens=100, block_size = block_size):
        for _ in range(max_new_tokens):
            idx = idx[:,-block_size:]
            logits,loss = self(idx)
            logits = logits[:,-1,:] # Last step .. last element in time direction 
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1) # give us 1 sample. 
            idx = torch.cat((idx,idx_next), dim=1)
        return idx        


# Optimizer 
model = BigramLangugageModel(n_embed).to(device)
total_params = sum(p.numel() for p in model.parameters())
print(f"Total Parameters: {total_params:,}")
optimizer = torch.optim.AdamW(model.parameters(), lr)


train_loss = []
val_loss = []
for epoch in tqdm(range(n_epochs)):
    xb,yb = get_batch('train')
    xb = xb.to(device)
    yb = yb.to(device)
    optimizer.zero_grad(set_to_none=True)
    logits,loss = model(xb,yb)
    loss.backward()
    optimizer.step()
    if epoch % 1000 == 0:
        with torch.no_grad():
            vb,yb = get_batch('test')
            vb = vb.to(device) 
            yb = yb.to(device)
            logits_val, loss_val = model(vb,yb)
            val_loss.append(loss_val.item())
            train_loss.append(loss.item())
            tqdm.write(f"Epoch {epoch+1}/{n_epochs} : Train Loss : {loss.item():.4f} | Val Loss : {loss_val.item():.4f}")
        
    
with torch.no_grad():
    start = "Execute all things; for no kind of traffic "
    sample = torch.tensor(encode(start))
    sample = sample.view(1,-1).to(device)

    print(decode(model.generate(idx = sample, max_new_tokens=500)[0].tolist()))
plt.figure()
plt.plot(train_loss)
plt.plot(val_loss)
plt.show()

