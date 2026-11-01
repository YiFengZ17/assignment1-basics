import torch
from einops import einsum
from einops import rearrange
from cs336_basics.part2_model.linear import Linear
from cs336_basics.part2_model.attention import scaled_dot_product_attention
from cs336_basics.part2_model.rope import RoPE

class MultiHeadSelfAttention(torch.nn.Module):
    def __init__(self,d_model,num_heads,device=None,dtype=None,rope=None):
        super().__init__()
        assert d_model % num_heads == 0

        self.num_heads = num_heads
        self.q_proj = Linear(d_model,d_model,device=device,dtype=dtype)
        self.k_proj = Linear(d_model,d_model,device=device,dtype=dtype)
        self.v_proj = Linear(d_model,d_model,device=device,dtype=dtype)
        self.o_proj = Linear(d_model,d_model,device=device,dtype=dtype)
        self.rope = rope

    def forward(self,x,token_positions=None):
        # x.shape == (batch_size, seq_len, d_model) -> head.shape == (b, h, s, d_k)
        # 交换s,h，是为了让每batch每个head都有(s,d)的形状 
        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)
        
        Q = rearrange(Q,"... s (h d) -> ... h s d", h=self.num_heads)
        K = rearrange(K,"... s (h d) -> ... h s d", h=self.num_heads)
        V = rearrange(V,"... s (h d) -> ... h s d", h=self.num_heads)

        if self.rope is not None:
            if token_positions is None:
                # 没有给token_positions就自建一维(seq_len, )，后续查表变为(seq_len,d_k//2)
                # 最终计算时前两维自动广播对齐
                token_positions = torch.arange(x.shape[-2], device=x.device)
        
            # (b,seq_len)-> (b,1,seq_len)， 对齐 h维度，方便广播
            rope_positions = token_positions.unsqueeze(-2)

            # Q_pre.shape == Q_after.shape == (b,h,s,d_k)
            Q = self.rope(Q,rope_positions)
            K = self.rope(K,rope_positions)
        
        # 约定最后两维(s,d)
        seq_len = x.shape[-2]
        # 构造下三角掩码为True
        casual_mask = torch.ones(seq_len,seq_len,device=x.device,dtype=torch.bool).tril()
        
        output = scaled_dot_product_attention(Q,K,V,mask=casual_mask)
        output = rearrange(output, "... h s d -> ... s (h d)")
        # output 进行投影，学习如何组合这些特征
        return self.o_proj(output)

