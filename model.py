from torch import nn
import torch
import math

class PositionalEmbeddings(nn.Module):
    def __init__(self, dim_meaning):
        super().__init__()
        self.dim_meaning = dim_meaning

    def forward(self, seq_len):
        pe = torch.zeros(self.dim_meaning, seq_len)
        position = torch.arange(seq_len)
        dim_index = torch.arange(0, self.dim_meaning, 2)
        div_term = torch.exp(dim_index * (-9.21034037/self.dim_meaning))
        angles = div_term[:, None] * position[None, :]
        even = torch.sin(angles)
        odd = torch.cos(angles)
        pe[0::2, :] = even
        pe[1::2, :] = odd
        return pe.T

    
# Small Language Model
class SLM(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, nhead, nlayer, seq_len):
        super().__init__()
        # Turns a token ID into the "meaning vector" (embedding)
        self.embeddings = nn.Embedding(vocab_size, embedding_dim)
        # Helps the model learn where each token is in the text
        self.register_buffer("positional_embeddings", PositionalEmbeddings(embedding_dim)(seq_len), persistent=False)
        # Helps the model determine how each word relates to each other word, stores facts/memories, and reasoning
        t_layer = nn.TransformerEncoderLayer(d_model=embedding_dim, nhead=nhead, dim_feedforward=hidden_dim, 
                                             batch_first=True, norm_first=True, activation="gelu", dropout=0.0) 
        self.transformer = nn.TransformerEncoder(t_layer, nlayer, norm=nn.LayerNorm(embedding_dim))
        # Scores each possible next token, eventually turned into a probability
        self.linear = nn.Linear(embedding_dim, vocab_size)
        self.linear.weight = self.embeddings.weight
        self.register_buffer("mask", nn.Transformer.generate_square_subsequent_mask(seq_len), persistent=False)

        # Randomize every encoder layer's starting weights to different values. 
        # Also randomizes the embedding weights.
        for name, p in self.named_parameters():
            if name.endswith("out_proj.weight") or name.endswith("linear2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * nlayer))
            elif p.ndim > 1:
                nn.init.normal_(p, mean=0.0, std=0.02)
            elif name.endswith("bias"):
                nn.init.zeros_(p)

    def forward(self, x):
        x = self.embeddings(x)*math.sqrt(self.embeddings.embedding_dim) + self.positional_embeddings[:len(x[0])]
        # is_causal: predict the next token only using the previous tokens as context
        x = self.transformer(x, is_causal=True, mask=self.mask[:len(x[0]), :len(x[0])])
        x = self.linear(x)
        return x