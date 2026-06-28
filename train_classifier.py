
from datasets import load_dataset
import tiktoken
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn 
from torch.nn import functional as F
torch.manual_seed(1337)
import matplotlib.pyplot as plt
from tqdm import tqdm 


block_size = 8 
batch_size = 16
n_epochs = 5
lr= 3e-4
n_embed = 256
n_heads= 4
n_layers = 6
dropout = 0.2

device = 'mps' if torch.backends.mps.is_available() else 'cpu'
print(f"Using Device : {device}")


tokenizer = tiktoken.get_encoding("cl100k_base")

PAD_TOKEN = tokenizer.n_vocab
vocab_size = tokenizer.n_vocab + 1
MAX_LENGTH = 64

texts = []
labels = []
dataset = load_dataset("sms_spam")['train']

for item in dataset:
    texts.append(item['sms'])
    labels.append(item['label'])


X_train, X_test, y_train, y_test = train_test_split(
    texts,
    labels,
    test_size=0.3,
    random_state=42,
    stratify=labels
)

class SMSDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=MAX_LENGTH):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pad_token = tokenizer.n_vocab

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        tokens = self.tokenizer.encode(text)
        # optional end-of-text token
        tokens.append(self.tokenizer.eot_token)
        tokens = tokens[:self.max_length]
        seq_len = len(tokens)
        padding = self.max_length - seq_len 
        tokens += [self.pad_token] * padding
        attention_mask = [1] * seq_len + [0] * padding
        return {
            "input_ids": torch.tensor(tokens, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.bool),
            "label": torch.tensor(label, dtype=torch.long),
        }
train_dataset = SMSDataset(
    X_train,
    y_train,
    tokenizer,
    MAX_LENGTH,
)

test_dataset = SMSDataset(
    X_test,
    y_test,
    tokenizer,
    MAX_LENGTH,
)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False,
)

# batch = next(iter(train_loader))

# print(batch["input_ids"].shape)
# print(batch["attention_mask"].shape)
# print(batch["label"].shape)
# sample = batch["input_ids"][0]
# tokens = sample.tolist()
# # Remove padding
# tokens = [t for t in tokens if t != PAD_TOKEN]
# print(tokenizer.decode(tokens))
# print(batch["label"][0].item())
import torch

labels = torch.tensor(y_train)

print("Ham :", (labels == 0).sum().item())
print("Spam:", (labels == 1).sum().item())

def evaluate(model, dataloader):
    model.eval()
    total = 0
    correct = 0
    total_loss = 0.0
    with torch.no_grad():
        for batch in tqdm(dataloader,leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            logits, loss = model(input_ids, labels,attention_mask)
            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    accuracy = correct / total
    avg_loss = total_loss / len(dataloader)
    return avg_loss, accuracy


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

    def forward(self,x, attention_mask=None ):
        k = self.key(x)
        v = self.value(x)
        q = self.query(x)

        wei = (k.size(-1) ** -0.5) * (q @ k.transpose(-2,-1))
        if attention_mask is not None:
            wei = wei.masked_fill(
                ~attention_mask[:, None, :],
                float("-inf")
            )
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

    def forward(self,x,attention_mask=None):
        out =  torch.cat ([
            h(x,attention_mask) for h in self.mheads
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

    def forward(self,x, attention_mask=None ):
        x = x + self.sa(self.ln1(x), attention_mask)
        x = x + self.ffwd(self.ln2(x))
        return x 

class TransformerClassifier(nn.Module):
    def __init__(self, n_embed, vocab_size=vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embed)
        self.position_embeddings = nn.Embedding(MAX_LENGTH, n_embed)
        self.classifier = nn.Linear(n_embed, 2)
        # self.block = nn.Sequential(
        #     Block(n_embed, n_heads = 4),
        #     Block(n_embed, n_heads = 4),
        #     Block(n_embed, n_heads = 4),
        # )
        # self.block = nn.Sequential(*[Block(n_embed, n_heads) for _ in range(n_layers)]) # sequential pass only one arg. replace with modulelist
        self.blocks = nn.ModuleList([
            Block(n_embed, n_heads) for _ in range(n_layers)
        ])
        self.last_ln = nn.LayerNorm(n_embed)

    def forward(self, idx, target=None,attention_mask=None):
        B,T = idx.shape 
        poss = torch.arange(T, device=idx.device)
        tokens = self.token_embedding_table(idx) # 
        pos = self.position_embeddings(poss)
        z = tokens + pos
        for block in self.blocks:
            z = block(z, attention_mask)
        z = self.last_ln(z)

        mask = attention_mask.unsqueeze(-1).float()
        z = (z * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1)
        # z = z / denom

        logits = self.classifier(z)
        loss = None
        if target is not None:
            loss = F.cross_entropy(logits, target)
        return logits,loss

# Optimizer 
model = TransformerClassifier(n_embed).to(device)
total_params = sum(p.numel() for p in model.parameters())
print(f"Total Parameters: {total_params:,}")
optimizer = torch.optim.AdamW(model.parameters(), lr)


train_loss = []
val_loss = []
for epoch in range(n_epochs):
    model.train()
    total_loss = 0.0
    for batch in tqdm(train_loader, leave=False):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)
        optimizer.zero_grad(set_to_none=True)
        logits, loss = model(input_ids, labels,attention_mask)
        total_loss += loss.item()
        loss.backward()
        optimizer.step()
    avg_train_loss = total_loss / len(train_loader)

    loss_val, accuracy = evaluate(model, test_loader)
    train_loss.append(avg_train_loss)
    val_loss.append(loss_val)
    tqdm.write(
        f"Epoch {epoch+1:3d}/{n_epochs} | "
        f"Train Loss: {avg_train_loss:.4f} | "
        f"Val Loss: {loss_val:.4f} | "
        f"Accuracy: {accuracy:.4f}"
    )

plt.figure()
plt.plot(train_loss)
plt.plot(val_loss)
plt.show()

