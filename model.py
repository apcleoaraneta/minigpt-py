from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 512
    block_size: int = 256
    n_embd: int = 256
    n_head: int = 4
    n_layer: int = 6
    dropout: float = 0.2

    def __post_init__(self) -> None:
        if not self.n_embd % self.n_head == 0:
            raise ValueError ("n_embd must be divisible by n_head")


class TokenPositionEmbedding(nn.Module):
    def __init__(self, vocab_size: int, block_size: int, n_embd: int) -> None:
        super().__init__()
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size,n_embd)
        self.position_embedding = nn.Embedding(block_size,n_embd)
        


    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        length = idx.shape[1]
        if self.block_size < length:
            raise ValueError ("Sequence length exceeds block_size")
        token_emb= self.token_embedding(idx)
        positions = torch.arange(start = 0, end = length,dtype = None, device = idx.device)
        position_emb = self.position_embedding(positions)
        embeddings = token_emb + position_emb
        return embeddings

class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.head_dim = config.n_embd//config.n_head
        self.Q = nn.Linear(in_features=config.n_embd, out_features = config.n_embd)
        self.K = nn.Linear(in_features=config.n_embd, out_features = config.n_embd)
        self.V = nn.Linear(in_features=config.n_embd, out_features = config.n_embd)
        self.output_projection = nn.Linear(in_features=config.n_embd, out_features = config.n_embd)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.out_dropout = nn.Dropout(config.dropout)
        causal_mask = torch.tril(torch.ones(config.block_size, config.block_size))
        self.register_buffer("causal_mask", causal_mask)
      
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.Q(x)
        k = self.K(x)
        v = self.V(x)
        B,T,C = x.shape
        q = q.view(B,T, self.n_head, self.head_dim)
        q = q.transpose(1,2)
        k = k.view(B,T, self.n_head, self.head_dim)
        k = k.transpose(1,2)
        k_transposed = k.transpose(2,3)
        v = v.view(B,T, self.n_head, self.head_dim)
        v = v.transpose(1,2)
        attn_scores = (q @ k_transposed) / math.sqrt(self.head_dim)
        attn_scores = attn_scores.masked_fill(self.causal_mask[:T, :T] == 0, -torch.inf)
        attn_weights = F.softmax(attn_scores,3)
        attn_weights = self.attn_dropout(attn_weights)
        attn_output = attn_weights @ v
        attn_output = attn_output.transpose(1,2)
        attn_output = attn_output.reshape(B,T, self.n_head * self.head_dim)
        attn_output = self.output_projection(attn_output)
        attn_output = self.out_dropout(attn_output)
        return attn_output

class FeedForward(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        
        super().__init__()
        hidden_dim = 4 * config.n_embd
        self.gelu = nn.GELU()
        self.fc1 = nn.Linear(config.n_embd, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)
        

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.fc1(x)
        hidden = self.gelu(hidden)
        hidden = self.fc2(hidden)
        hidden = self.dropout(hidden)
        return hidden

class TransformerBlock(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ffwd = FeedForward(config)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.ln1(x)
        x_norm = self.attn(x_norm)
        x = x + x_norm
        x_norm = self.ln2(x)
        x_norm = self.ffwd(x_norm)
        x = x + x_norm
        return x

class MiniGPT(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = TokenPositionEmbedding(config.vocab_size, config.block_size, config.n_embd)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head= nn.Linear(config.n_embd, config.vocab_size)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = self.embedding(idx)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            B, T = idx.shape
            logits_flat = logits.reshape(B*T, self.config.vocab_size)
            targets_flat = targets.reshape(B*T)
            loss = F.cross_entropy(logits_flat, targets_flat)
        return logits, loss

    def count_parameters(self) -> int:
        return sum (
            p.numel()
            for p in self.parameters()
            if p.requires_grad
        )
        