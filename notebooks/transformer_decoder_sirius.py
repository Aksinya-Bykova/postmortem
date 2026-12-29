"""Sirius decoder demo with a hand-calculable and a pretrained mode.

Board mode needs torch and tiktoken:
    python3 -m pip install torch tiktoken
GPT-2 mode also needs Transformers < 5 and downloads the GPT-2 checkpoint:
    python3 -m pip install 'transformers<5'

Architecture/naming adapted for teaching from Karpathy's nanoGPT (MIT):
https://github.com/karpathy/nanoGPT
"""

import code
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import tiktoken


MODE = "board"  # "board" uses fixed hand values; "gpt2" loads pretrained GPT-2
input_text = "Hello world!"


def run_gpt2_mode(encoding, token_ids, tokens, token_labels, input_text):
    """Load real GPT-2 weights and expose the first block's intermediate values."""
    from transformers import GPT2LMHeadModel

    model = GPT2LMHeadModel.from_pretrained("gpt2").eval()
    block = model.transformer.h[0]
    captured = {}

    def capture_qkv(module, inputs, output):
        captured["qkv"] = output.detach()[0]

    hook = block.attn.c_attn.register_forward_hook(capture_qkv)
    try:
        with torch.no_grad():
            outputs = model(
                token_ids.unsqueeze(0),
                output_attentions=True,
                output_hidden_states=True,
                use_cache=False,
            )
    finally:
        hook.remove()

    T = len(token_ids)
    d_model = model.config.n_embd
    n_head = model.config.n_head
    head_dim = d_model // n_head
    qkv = captured["qkv"]
    Q_full, K_full, V_full = qkv.split(d_model, dim=-1)
    Q = Q_full.view(T, n_head, head_dim).transpose(0, 1)
    K = K_full.view(T, n_head, head_dim).transpose(0, 1)
    V = V_full.view(T, n_head, head_dim).transpose(0, 1)

    with torch.no_grad():
        positions = torch.arange(T, dtype=torch.long)
        token_embeddings = model.transformer.wte(token_ids)
        position_embeddings = model.transformer.wpe(positions)
        X = token_embeddings + position_embeddings
        X_norm1 = block.ln_1(X)

        code.interact(local=locals(), banner="", exitmsg="")


        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(head_dim)
        causal_mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
        masked_scores = scores.masked_fill(~causal_mask, float("-inf"))
        A = outputs.attentions[0][0]
        A_from_scores = F.softmax(masked_scores, dim=-1)
        attention_context = A @ V

        code.interact(local=locals(), banner="", exitmsg="")

        attention_context_concat = attention_context.transpose(0, 1).contiguous().view(T, d_model)
        attention_output = block.attn.c_proj(attention_context_concat)
        X_after_attention = X + attention_output

        code.interact(local=locals(), banner="", exitmsg="")


        X_norm2 = block.ln_2(X_after_attention)
        ffn_pre_activation = block.mlp.c_fc(X_norm2)
        ffn_hidden = block.mlp.act(ffn_pre_activation)
        ffn_output = block.mlp.c_proj(ffn_hidden)
        X_block = X_after_attention + ffn_output

        code.interact(local=locals(), banner="", exitmsg="")

        logits = outputs.logits[0, -1]
        probabilities = F.softmax(logits, dim=-1)
        top_probs, top_ids = torch.topk(probabilities, k=5)

    print("MODE=gpt2 | real pretrained weights | first layer, all 12 heads")
    print("GPT-2 model:", model.config.n_layer, "layers,", n_head, "heads, d_model=", d_model)
    print("Token pieces:", token_labels)
    print("Token IDs:", token_ids.tolist())
    print("Attention weights from model vs manually recomputed:",
          (A - A_from_scores).abs().max().item())
    print("Top five next-token candidates:")
    for token_id, probability in zip(top_ids.tolist(), top_probs.tolist()):
        print(token_id, repr(encoding.decode([token_id])), round(probability, 6))
    print("\nIn the console, try: Q[0], K[0], V[0], scores[0], A[0], X_block.shape")
    # Uncomment any line for a preview before opening the interactive console:
    # print("First head Q:\n", Q[0])
    # print("First head attention weights:\n", A[0])
    print("Type exit() to leave the console.\n")

    code.interact(local=locals(), banner="", exitmsg="")



if __name__ == "__main__":
    encoding = tiktoken.get_encoding("gpt2")
    token_ids = torch.tensor(encoding.encode(input_text), dtype=torch.long)
    tokens = [encoding.decode([int(token_id)]) for token_id in token_ids]
    token_labels = [repr(token) for token in tokens]
    T = len(token_ids)      # context lenght, number of tokens

    if MODE == "gpt2":
        run_gpt2_mode(encoding, token_ids, tokens, token_labels, input_text)

    elif MODE == "board":
        assert T == 3 and len(set(token_ids.tolist())) == 3, (
            "For a different phrase, update token_vectors and position_vectors too."
        )

        d_model = 4     # embedding size
        n_head = 1
        block_size = 16
        vocab_size = encoding.n_vocab
        wte = nn.Embedding(vocab_size, d_model)          # W_E (V, 4)
        wpe = nn.Embedding(block_size, d_model)          # P (16, 4)
        ln_1 = nn.LayerNorm(d_model, eps=1e-5)           # X_attn = X + Attention(Norm1(X)) (3, 4)
        c_attn = nn.Linear(d_model, 3 * d_model)         # Q/K/V, three concatinated blocks, (12, 4)
        c_proj = nn.Linear(d_model, d_model)             # attention output (4, 4)
        ln_2 = nn.LayerNorm(d_model, eps=1e-5)           # X_out = X_attn + FFN(Norm2(X_attn)) (3, 4)
        c_fc = nn.Linear(d_model, 4 * d_model)            # FFN d_model -> 4 * d_model
        mlp_c_proj = nn.Linear(4 * d_model, d_model)      # FFN 4 * d_model -> d_model
        lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # toy samples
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

        # toy samples
        W_Q = torch.eye(d_model)  # единичная матрица
        W_K = torch.eye(d_model)
        W_V = torch.tensor([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])

        with torch.no_grad():
            # some preparation nevermind
            wte.weight.zero_()
            wte.weight[token_ids] = token_vectors
            wpe.weight.zero_()
            wpe.weight[:T] = position_vectors
            for norm in (ln_1, ln_2):
                norm.weight.fill_(1.0)
                norm.bias.zero_()
            c_attn.weight.copy_(torch.cat((W_Q.T, W_K.T, W_V.T), dim=0))
            c_attn.bias.zero_()
            c_proj.weight.copy_(torch.eye(d_model))
            c_proj.bias.zero_()
            c_fc.weight.zero_()
            c_fc.weight[:d_model, :] = torch.eye(d_model)
            c_fc.bias.zero_()
            mlp_c_proj.weight.zero_()
            mlp_c_proj.weight[:, :d_model] = torch.eye(d_model)
            mlp_c_proj.bias.zero_()
            lm_head.weight = wte.weight

            positions = torch.arange(T, dtype=torch.long)
            token_embeddings = wte(token_ids)           # E (3, 4)
            position_embeddings = wpe(positions)        # P (3, 4)
            X = token_embeddings + position_embeddings  # X output
            X_norm1 = ln_1(X)                           # Norm1(X)

            # code.interact(local=locals())

            qkv = c_attn(X_norm1)
            Q, K, V = qkv.split(d_model, dim=-1)        # Q, K, V

            # code.interact(local=locals())

            scores = (Q @ K.T) / math.sqrt(d_model)
            causal_mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
            masked_scores = scores.masked_fill(~causal_mask, float("-inf")) # S_masked
            A = F.softmax(masked_scores, dim=-1)        # A

            # code.interact(local=locals())

            attention_context = A @ V                   # Masked Attention
            attention_output = c_proj(attention_context) # mulltiply by W_o
            X_after_attention = X + attention_output    # residual connections

            # code.interact(local=locals())

            X_norm2 = ln_2(X_after_attention)           # layer norm
            ffn_pre_activation = c_fc(X_norm2)          # W_1: d_model -> 4 * d_model
            ffn_hidden = F.relu(ffn_pre_activation)     # activation
            ffn_output = mlp_c_proj(ffn_hidden)         # W_2: 4 * d_model -> d_model
            X_block = X_after_attention + ffn_output    # X_out

            # code.interact(local=locals())

            last_hidden = X_block[-1]                   # last token embedding
            logits = lm_head(last_hidden)               # Z
            probabilities = F.softmax(logits, dim=-1)
            top_probs, top_ids = torch.topk(probabilities, k=5) # demonstrate

        print("MODE=board | fixed hand-calculable weights")
        print("Token pieces:", token_labels)
        print("Actual GPT-2 token IDs:", token_ids.tolist())
        print("Full logits shape:", tuple(logits.shape))
        print("Top five after softmax over the full GPT-2 vocabulary:")
        for token_id, probability in zip(top_ids.tolist(), top_probs.tolist()):
            print(token_id, repr(encoding.decode([token_id])), round(probability, 6))
        print("Probabilities are not meaningful language predictions: board-mode weights are hand-set.")
        print("\nIn the console, try: X.shape, X, Q, scores, A, wte.weight[token_ids]")
        # Uncomment any line for a preview before opening the interactive console:
        # print("X shape:", X.shape)
        # print("Q:\n", Q)
        # print("A:\n", A)
        print("Type exit() to leave the console.\n")

        code.interact(local=locals(), banner="", exitmsg="")


    else:
        raise ValueError("MODE must be 'board' or 'gpt2'.")
