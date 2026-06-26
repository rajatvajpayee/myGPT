
# Embeddings 
from secrets import token_bytes
import torch
import torch.nn as nn 
from torch.nn import functional as F
torch.manual_seed(1337)
import matplotlib.pyplot as plt
from tqdm import tqdm 


block_size = 8 
batch_size = 32
n_epochs = 10000
lr= 1e-3
n_embed = 128

with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)
vocab_size,''.join(chars)

stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s] # encoder: take a string, output a list of integers
decode = lambda l: ''.join([itos[i] for i in l]) # decoder: take a list of integers, output a string

data = torch.tensor(encode(text), dtype = torch.long)
data.shape, data.dtype
# train and test plsi t

n_train = int(0.9* len(data))
train = data[:n_train]
test  = data[n_train:]

def get_batch(split):
    data = train if split=='train' else test
    ix = torch.randint(len(data)-block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1: i+block_size + 1] for i in ix])

    return x,y


class BigramLangugageModel(nn.Module):
    def __init__(self, n_embed, vocab_size=vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embed)
        self.lm_head = nn.Linear(n_embed, vocab_size)

    def forward(self, idx, target=None):
        tokens = self.token_embedding_table(idx)
        logits = self.lm_head(tokens)
        if target is None:
            loss = None 
        else:
            B,T,C = logits.shape 
            logits = logits.view(B*T, C)
            targets = target.view(B*T)
            loss = F.cross_entropy(logits,targets)
        return logits,loss

    def generate(self, idx, max_new_tokens=100):
        for _ in range(max_new_tokens):
            logits,loss = self(idx)
            logits = logits[:,-1,:] # Last step .. last element in time direction 
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1) # give us 1 sample. 
            idx = torch.cat((idx,idx_next), dim=1)
        return idx        


# Optimizer 
model = BigramLangugageModel(n_embed)
optimizer = torch.optim.AdamW(model.parameters(), lr)


train_loss = []
val_loss = []
for epoch in range(n_epochs):
    xb,yb = get_batch('train')
    optimizer.zero_grad(set_to_none=True)
    logits,loss = model(xb,yb)
    loss.backward()
    optimizer.step()
    if epoch % 1000 == 0:
        with torch.no_grad():
            vb,yb = get_batch('test')
            logits_val, loss_val = model(vb,yb)
            val_loss.append(loss_val.item())
            train_loss.append(loss.item())
            print(f"Epoch {epoch+1}/{n_epochs} : Train Loss : {loss.item():.4f} | Val Loss : {loss_val.item():.4f}")
        
    


plt.figure()
plt.plot(train_loss)
plt.plot(val_loss)
plt.show()

