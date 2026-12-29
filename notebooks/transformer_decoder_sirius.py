"""Deterministic, one-block GPT-style decoder for the Sirius lesson.

Install/run:
    python3 -m pip install torch tiktoken
    python3 notebooks/transformer_decoder_sirius.py

Architecture/naming adapted for teaching from Karpathy's nanoGPT (MIT):
https://github.com/karpathy/nanoGPT
All parameter values used in the forward pass are overwritten explicitly:
the board example and code use the same fixed embeddings and weights.
"""

import code
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import tiktoken


# Keep this phrase for the matching hand calculation (3 unique GPT-2 tokens).
input_text = "Hello world!"


def show(name, value):
    """Print a tensor's shape and values without flooding the terminal."""
    print(f"\n{name}: shape={tuple(value.shape)}, dtype={value.dtype}")
    if value.ndim == 1 and value.numel() > 100:
        value = value[:10]
        print("(first 10 values)")
    elif value.ndim == 2 and value.numel() > 100:
        value = value[:5]
        print("(first 5 rows)")
    print(value.detach().cpu())


if __name__ == "__main__":
    encoding = tiktoken.get_encoding("gpt2")
    token_ids = torch.tensor(encoding.encode(input_text), dtype=torch.long)
    tokens = [encoding.decode([int(token_id)]) for token_id in token_ids]
    token_labels = [repr(token) for token in tokens]
    T = len(token_ids)      # context lenght, number of tokens

    assert T == 3 and len(set(token_ids.tolist())) == 3, (
        "For a different phrase, update token_vectors and position_vectors too."
    )

    d_model = 4     # embedding size
    n_head = 1
    block_size = 16
    vocab_size = encoding.n_vocab
    wte = nn.Embedding(vocab_size, d_model)          # W_E (50257, 4)
    wpe = nn.Embedding(block_size, d_model)          # P (16, 4)
    ln_1 = nn.LayerNorm(d_model, eps=1e-5)           # X_attn = X + Attention(Norm1(X)) (3, 4)
    c_attn = nn.Linear(d_model, 3 * d_model)         # Q/K/V, three concatinated blocks, (12, 4)
    c_proj = nn.Linear(d_model, d_model)             # attention output (4, 4)
    ln_2 = nn.LayerNorm(d_model, eps=1e-5)           # X_out = X_attn + FFN(Norm2(X_attn)) (3, 4)
    c_fc = nn.Linear(d_model, 4 * d_model)            # FFN d_model -> 4 * d_model
    mlp_c_proj = nn.Linear(4 * d_model, d_model)      # FFN 4 * d_model -> d_model
    ln_f = nn.LayerNorm(d_model, eps=1e-5)
    lm_head = nn.Linear(d_model, vocab_size, bias=False)

    # Explicit token vectors; adding positions gives three simple sign patterns.
    token_vectors = torch.tensor([
        [1.0,  1.0, -1.0, -1.0],  # "Hello"
        [0.9, -0.9,  1.0, -1.0],  # " world"
        [1.0, -1.1, -0.9,  1.0],  # "!"
    ])
    position_vectors = torch.tensor([
        [0.0,  0.0,  0.0, 0.0],
        [0.1, -0.1,  0.0, 0.0],
        [0.0,  0.1, -0.1, 0.0],
    ])

    # Projection matrices are written in the familiar (in, out) convention.
    W_Q = torch.eye(d_model)
    W_K = torch.eye(d_model)
    W_V = torch.tensor([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])

    with torch.no_grad():
        # All vocabulary rows start at zero; set the 3 actual GPT-2 IDs explicitly.
        wte.weight.zero_()
        wte.weight[token_ids] = token_vectors
        wpe.weight.zero_()
        wpe.weight[:T] = position_vectors

        # LayerNorm's learned scale and bias are explicit too.
        for norm in (ln_1, ln_2, ln_f):
            norm.weight.fill_(1.0)
            norm.bias.zero_()

        # PyTorch Linear stores (out, in), so transpose each board matrix.
        c_attn.weight.copy_(torch.cat((W_Q.T, W_K.T, W_V.T), dim=0))
        c_attn.bias.zero_()
        c_proj.weight.copy_(torch.eye(d_model))
        c_proj.bias.zero_()

        # Simple FFN: copy the first d_model features through a ReLU.
        c_fc.weight.zero_()
        c_fc.weight[:d_model, :] = torch.eye(d_model)
        c_fc.bias.zero_()
        mlp_c_proj.weight.zero_()
        mlp_c_proj.weight[:, :d_model] = torch.eye(d_model)
        mlp_c_proj.bias.zero_()

        # Tie the output projection to the input embedding table, as in nanoGPT.
        lm_head.weight = wte.weight

        positions = torch.arange(T, dtype=torch.long)
        token_embeddings = wte(token_ids)
        position_embeddings = wpe(positions)
        X = token_embeddings + position_embeddings

        X_norm1 = ln_1(X)
        qkv = c_attn(X_norm1)
        Q, K, V = qkv.split(d_model, dim=-1)

        scores = (Q @ K.T) / math.sqrt(d_model)
        causal_mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
        masked_scores = scores.masked_fill(~causal_mask, float("-inf"))
        A = F.softmax(masked_scores, dim=-1)
        attention_context = A @ V
        attention_output = c_proj(attention_context)
        X_after_attention = X + attention_output

        X_norm2 = ln_2(X_after_attention)
        ffn_pre_activation = c_fc(X_norm2)
        ffn_hidden = F.relu(ffn_pre_activation)
        ffn_output = mlp_c_proj(ffn_hidden)
        X_block = X_after_attention + ffn_output
        X_final = ln_f(X_block)

        last_hidden = X_final[-1]
        logits = lm_head(last_hidden)
        candidate_logits = logits[token_ids]
        candidate_probs = F.softmax(candidate_logits, dim=-1)

    print("Text:", input_text)
    print("Tokenizer: tiktoken gpt2")
    print("Token pieces:", token_labels)
    print("Actual GPT-2 token IDs:", token_ids.tolist())
    print("Forward-pass weights are fixed explicitly; constructor defaults were overwritten.")
    print("Full logits shape:", tuple(logits.shape))
    print("Softmax restricted to the three prompt tokens (for a compact demo):")
    for token_id, token, logit, probability in zip(
        token_ids.tolist(), tokens, candidate_logits.tolist(), candidate_probs.tolist()
    ):
        print(token_id, repr(token), round(logit, 4), round(probability, 4))
    print("This restricted distribution is not a real language-model prediction.")
    print("\nTry: Q, K, V, scores, A, show('X', X), wte.weight[token_ids]")
    print("Type exit() to leave the console.\n")
    code.interact(local=locals(), banner="Fixed nanoGPT-style decoder state", exitmsg="")
