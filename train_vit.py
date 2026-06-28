
from datasets import load_dataset
import tiktoken
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn 
from torch.nn import functional as F
import matplotlib.pyplot as plt
from tqdm import tqdm
from torchvision.datasets import CIFAR10
from torchvision import transforms
import time 

torch.manual_seed(1337)

block_size = 8 
batch_size = 16
n_epochs = 5
lr= 3e-4
n_embed = 256
n_heads= 4
n_layers = 6
dropout = 0.0

device = 'mps' if torch.backends.mps.is_available() else 'cpu'
print(f"Using Device : {device}")




tokenizer = tiktoken.get_encoding("cl100k_base")

PAD_TOKEN = tokenizer.n_vocab
vocab_size = tokenizer.n_vocab + 1
MAX_LENGTH = 64

transform = transforms.Compose([
    transforms.ToTensor()
])

train_dataset = CIFAR10(
    root="./data_cifar",
    train=True,
    download=True,
    transform=transform
)

test_dataset = CIFAR10(
    root="./data_cifar",
    train=False,
    download=True,
    transform=transform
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

class PatchEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(
            3, n_embed, 
            kernel_size =4,
            stride=4
        )
    
    def forward(self,x):
        x = self.proj(x)
        B,C,H,W = x.shape
        x = x.flatten(2) # flatten h,w = B,n_embed,H*W
        x = x.transpose(-2,-1) # B,H*W,n_embed
        return x 

def evaluate(model, dataloader):
    model.eval()
    total = 0
    correct = 0
    total_loss = 0.0
    with torch.no_grad():
        for batch in tqdm(dataloader,leave=False):
            input_ids = batch[0].to(device)
            labels = batch[1].to(device)
            logits, loss = model(input_ids, labels)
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

    def forward(self,x ):
        k = self.key(x)
        v = self.value(x)
        q = self.query(x)

        wei = (k.size(-1) ** -0.5) * (q @ k.transpose(-2,-1))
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

class TransformerClassifier(nn.Module):
    def __init__(self,img_size=32,patch_size=4,n_embed=n_embed,num_classes=10):
        super().__init__()
        self.num_patches= (img_size // patch_size) ** 2
        self.patch_embed = PatchEmbedding()
        self.classifier = nn.Linear(n_embed, 10)
        self.blocks = nn.ModuleList([
            Block(n_embed, n_heads) for _ in range(n_layers)
        ])
        self.last_ln = nn.LayerNorm(n_embed)
        self.cls_token = nn.Parameter(
                torch.randn(1, 1, n_embed)
            )
        self.pos_embedding = nn.Parameter(torch.randn(1,self.num_patches + 1,n_embed)) # B,H*W,n_embed


    def forward(self, images, target=None):
        B = images.size(0)
        z = self.patch_embed(images)
        cls = self.cls_token.expand(B,-1,-1)
        z = torch.cat([cls,z], dim=1) 
        z = z + self.pos_embedding
        for block in self.blocks:
            z = block(z)
        z = self.last_ln(z)
        cls = z[:,0]
        logits = self.classifier(cls)
        loss = None
        if target is not None:
            loss = F.cross_entropy(logits, target)
        return logits,loss

# Optimizer 
model = TransformerClassifier().to(device)
total_params = sum(p.numel() for p in model.parameters())
print(f"Total Parameters: {total_params:,}")
optimizer = torch.optim.AdamW(model.parameters(), lr)



start_time = time.time()

train_loss = []
val_loss = []
for epoch in range(n_epochs):
    model.train()
    total_loss = 0.0
    for batch in tqdm(train_loader, leave=False):
        input_ids = batch[0].to(device)
        labels = batch[1].to(device)
        optimizer.zero_grad(set_to_none=True)
        logits, loss = model(input_ids, labels)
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

print(f"(Training + eval) time for {n_epochs} : {int(time.time()-start_time) // 60} minutes")

torch.save(model.state_dict(), "vit_classifier_wo_dropout.pth")

plt.figure()
plt.plot(train_loss)
plt.plot(val_loss)
plt.show()

