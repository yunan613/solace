"""
A from-scratch mini Transformer encoder -- a teaching script, fully decoupled from the
production pipeline above.
============================================================================
This script is not used by ComfortBot (production uses sentence-transformers in
embedding_backend.py, an already-trained, proven-effective model built by someone
else). The purpose here is to make "how is an embedding actually computed" no longer
a black box -- implementing the one-hot -> embedding -> self-attention -> output
pipeline by hand, actually training it, and watching the loss actually go down.

Run:
    pip install torch
    python learning/mini_transformer_encoder.py

The task: masked character prediction (similar to BERT's MLM, but simplified to a
character-level, single-layer task), using the quote library's text as training
corpus -- randomly masking one character in each sentence and having the model guess
what it is from context. This task was chosen because it's simple enough that a small
dataset of a few dozen quotes can make the loss visibly drop, while still fully
covering the "embedding + self-attention + output layer" structure end to end.

Note: the self-attention here is hand-written matrix operations, not
nn.MultiheadAttention -- this is deliberate, so every shape change at every step is
completely visible and easy to check against the formulas.
"""

import json
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------
# Step 1: Prepare the data -- a character-level tokenizer (for mixed Chinese/English
# text, character-level is simpler and more reliable than word-level)
# ----------------------------------------------------------------------
def build_vocab(texts):
    chars = sorted(set("".join(texts)))
    specials = ["[PAD]", "[MASK]"]
    vocab = specials + chars
    stoi = {ch: i for i, ch in enumerate(vocab)}
    itos = {i: ch for ch, i in stoi.items()}
    return stoi, itos


def load_texts(jsonl_path):
    texts = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                texts.append(json.loads(line)["text"])
    return texts


# ----------------------------------------------------------------------
# Step 2: Positional Encoding -- since self-attention itself has no notion of word
# order, "position" information needs to be added into the embedding separately
# (using the sine/cosine formula from the original Transformer paper here)
# ----------------------------------------------------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=256):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        return x + self.pe[:, : x.size(1), :]


# ----------------------------------------------------------------------
# Step 3: Multi-Head Self-Attention -- hand-written implementation, matching the
# formula:
#   Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) V
# "Multi-head" means: split d_model into num_heads pieces, compute attention
# independently on each piece, then concatenate back together. This lets the model
# attend to context from "multiple angles" at once (e.g. one head might pick up on
# grammatical relationships, another on semantic similarity -- though what each head
# actually learns in practice can only be confirmed by analyzing the trained model
# afterward).
# ----------------------------------------------------------------------
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be evenly divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        batch, seq_len, _ = x.shape

        Q = self.W_q(x)  # (batch, seq_len, d_model)
        K = self.W_k(x)
        V = self.W_v(x)

        # Split into heads: (batch, seq_len, num_heads, d_k) -> (batch, num_heads, seq_len, d_k)
        Q = Q.view(batch, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        # Attention scores: (batch, num_heads, seq_len, seq_len)
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            # positions where mask=True (e.g. padding) get filled with -inf, so their
            # probability becomes 0 after softmax
            scores = scores.masked_fill(mask, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        out = attn_weights @ V  # (batch, num_heads, seq_len, d_k)

        # Concatenate heads back together: (batch, seq_len, num_heads, d_k) -> (batch, seq_len, d_model)
        out = out.transpose(1, 2).contiguous().view(batch, seq_len, self.d_model)
        return self.W_o(out)


# ----------------------------------------------------------------------
# Step 4: A complete Encoder Layer = Self-Attention + residual connection + LayerNorm
#                                    + feed-forward network (FFN) + residual connection + LayerNorm
# ----------------------------------------------------------------------
class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadSelfAttention(d_model, num_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Residual connection: output = input + sublayer(input), so gradients can
        # take a direct "shortcut" back to shallower layers, avoiding vanishing
        # gradients as the network gets deeper (directly related to the
        # backpropagation question you asked earlier).
        attn_out = self.attn(x, mask=mask)
        x = self.norm1(x + self.dropout(attn_out))

        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        return x


# ----------------------------------------------------------------------
# Step 5: The full mini Transformer encoder = token embedding + positional encoding
#                                             + several stacked EncoderLayers + output layer
# ----------------------------------------------------------------------
class MiniTransformerEncoder(nn.Module):
    def __init__(self, vocab_size, d_model=64, num_heads=4, d_ff=128, num_layers=2, max_len=128):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)  # this is the "lookup table" we discussed earlier
        self.pos_encoding = PositionalEncoding(d_model, max_len)
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff) for _ in range(num_layers)
        ])
        self.output_head = nn.Linear(d_model, vocab_size)  # used for the masked character prediction task

    def forward(self, token_ids, mask=None):
        x = self.token_embedding(token_ids)          # (batch, seq_len, d_model)
        x = self.pos_encoding(x)
        for layer in self.layers:
            x = layer(x, mask=mask)
        logits = self.output_head(x)                  # (batch, seq_len, vocab_size)
        return logits

    def encode(self, token_ids, mask=None):
        """If you just want the sentence's embedding (not a prediction), use this
        method -- it takes the mean of every position's output as the whole
        sentence's vector."""
        x = self.token_embedding(token_ids)
        x = self.pos_encoding(x)
        for layer in self.layers:
            x = layer(x, mask=mask)
        return x.mean(dim=1)  # (batch, d_model) -- the simplest way to get a sentence-level embedding, by averaging


# ----------------------------------------------------------------------
# Training loop: masked character prediction
# ----------------------------------------------------------------------
def make_batch(texts, stoi, mask_token_id, pad_token_id, max_len=64):
    batch_input, batch_target, batch_mask_positions = [], [], []
    for text in texts:
        ids = [stoi.get(ch, pad_token_id) for ch in text[:max_len]]
        if len(ids) < 2:
            continue
        mask_pos = random.randrange(len(ids))
        target = ids[mask_pos]
        masked_ids = ids.copy()
        masked_ids[mask_pos] = mask_token_id

        pad_len = max_len - len(masked_ids)
        masked_ids += [pad_token_id] * pad_len

        batch_input.append(masked_ids)
        batch_target.append(target)
        batch_mask_positions.append(mask_pos)

    return (
        torch.tensor(batch_input, dtype=torch.long),
        torch.tensor(batch_target, dtype=torch.long),
        batch_mask_positions,
    )


def train(jsonl_path="data/quotes_placeholder.jsonl", epochs=200):
    texts = load_texts(jsonl_path)
    stoi, itos = build_vocab(texts)
    vocab_size = len(stoi)
    mask_id, pad_id = stoi["[MASK]"], stoi["[PAD]"]

    model = MiniTransformerEncoder(vocab_size=vocab_size, d_model=64, num_heads=4, d_ff=128, num_layers=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    print(f"Vocabulary size: {vocab_size}, training samples: {len(texts)}")
    for epoch in range(epochs):
        inputs, targets, mask_positions = make_batch(texts, stoi, mask_id, pad_id)

        # Padding mask: the [PAD] used to pad short sentences up to max_len isn't real
        # content and shouldn't participate in the attention computation. The shape
        # (batch, 1, 1, seq_len) automatically broadcasts against scores' shape
        # (batch, num_heads, seq_len, seq_len), masking out all attention "looking at"
        # PAD positions.
        pad_mask = (inputs == pad_id).unsqueeze(1).unsqueeze(1)
        logits = model(inputs, mask=pad_mask)  # (batch, seq_len, vocab_size)

        # Only take the logits at each sample's "masked position" to compute the loss;
        # other positions don't participate.
        batch_idx = torch.arange(len(mask_positions))
        pos_idx = torch.tensor(mask_positions)
        masked_logits = logits[batch_idx, pos_idx]  # (batch, vocab_size)

        loss = F.cross_entropy(masked_logits, targets)

        optimizer.zero_grad()
        loss.backward()   # this is the backpropagation we've discussed, actually happening here
        optimizer.step()  # this is the "adjust all weights based on the gradient" step

        if epoch % 20 == 0 or epoch == epochs - 1:
            pred = masked_logits.argmax(dim=-1)
            acc = (pred == targets).float().mean().item()
            print(f"epoch {epoch:3d}  loss={loss.item():.4f}  masked-char-acc={acc:.2%}")

    print("\nTraining complete. The loss should drop from its initial value near "
          f"ln(vocab_size)≈{math.log(vocab_size):.2f} to something noticeably lower -- "
          "if it did, that confirms the whole embedding + self-attention + "
          "backpropagation mechanism is actually working in your code.")
    return model, stoi, itos


if __name__ == "__main__":
    train()
