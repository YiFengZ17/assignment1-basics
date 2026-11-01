import torch
from cs336_basics.part2_model.rmsnorm import RMSnorm
from cs336_basics.part2_model.attention import scaled_dot_product_attention
from cs336_basics.part2_model.multihead_attention import MultiHeadSelfAttention
from cs336_basics.part2_model.swiglu import SwiGLU 
from cs336_basics.part2_model.rope import RoPE
# pre_norm(norm before ff) with residual

class TransformerBlock(torch.nn.Module):
    def __init__(self, d_model,num_heads, d_ff, max_seq_len,
                 theta,device=None,dtype=None):
        super().__init__()

        self.rmsnorm1 = RMSnorm(d_model,eps=1e-5,device=device,dtype=dtype)
        self.rmsnorm2 = RMSnorm(d_model,eps=1e-5,device=device,dtype=dtype)
        self.rope = RoPE(
                        theta=theta,
                         d_k=d_model // num_heads,
                         max_seq_len=max_seq_len,
                         device=device,
                         dtype=dtype,
                         )
        self.Attention = MultiHeadSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            device=device,
            dtype=dtype,
            rope=self.rope
        )
        # feedforward layer
        self.swiglu = SwiGLU(
            d_model=d_model,
            d_ff=d_ff,
            device=device,
            dtype=dtype,
        )
    def forward(self,x, token_positions=None):
        y = x + self.Attention(self.rmsnorm1(x),token_positions)
        z = y + self.swiglu(self.rmsnorm2(y))
        return z
