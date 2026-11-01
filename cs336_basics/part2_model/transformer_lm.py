import torch
from cs336_basics.part2_model.transformer_block import TransformerBlock
from cs336_basics.part2_model.embedding import Embedding
from cs336_basics.part2_model.rmsnorm import RMSnorm
from cs336_basics.part2_model.linear import Linear

class TransformerLM(torch.nn.Module):
    def __init__(
        self, vocab_size, context_length, d_model,
        num_layers, num_heads, d_ff, rope_theta,
        device=None, dtype=None,
    ):
        super().__init__()

        self.embed = Embedding(
            num_embedding=vocab_size,
            embedding_dim=d_model,
            device=device,
            dtype=dtype,
        )
        self.layers = torch.nn.ModuleList([
                   TransformerBlock(
                        d_model=d_model,
                        num_heads=num_heads,
                        d_ff=d_ff,
                        max_seq_len=context_length,
                        theta=rope_theta,
                        device=device,
                        dtype=dtype,
                    )
                    for _ in range(num_layers)
        ])
 
        self.rmsnorm_final = RMSnorm(
            d_model=d_model,
            eps=1e-5,
            device=device,
            dtype=dtype,
        )
        self.mpl = Linear(
            in_features=d_model,
            out_features=vocab_size,
            device=device,
            dtype=dtype,
        )
    def forward(self,token_ids):
        x = self.embed(token_ids)
        for layer in self.layers:
            x = layer(x)
        x = self.rmsnorm_final(x)
        logits = self.mpl(x)
        return logits

        