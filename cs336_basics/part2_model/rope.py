import torch

class RoPE(torch.nn.Module):
    def __init__(self, theta, d_k, max_seq_len, device=None, dtype=None):
        super().__init__()
        ## 要求 d_k 是偶数才能两两分组
        assert d_k % 2 == 0

        indices = torch.arange(0,d_k,2,device=device,dtype=torch.float32)
        frequencies = theta ** (-indices / d_k)
        positions = torch.arange(max_seq_len,device=device,dtype=torch.float32)

        
        # create angle table, using broadcasting to add dim
        # angles.shape(max_seq_len, d_k // 2) max_seq_len是RoPE预计算的长度
        angles = positions[:, None] * frequencies[None, :]

        # 计算cos sin值，缓冲区为了时这些值可随模型迁移设备，而不被optimiz训练er
        #self.register_buffer("cos", angles.cos(),persistent=False)
        #self.register_buffer("sin", angles.sin(),persistent=False)
        self.cos = angles.cos()
        self.sin = angles.sin()
    def forward(self,x,token_positions):
        # x.shape(b,h,s,d_k) 
        # token_positions.shape(b,1,s)
        # cos.shape == (b,1,s,d_k // 2)
        cos = self.cos[token_positions].to(x.dtype) 
        sin = self.sin[token_positions].to(x.dtype)
        # even.shape(b,h,s,d_k//2)
        even = x[..., 0::2]
        odd = x[..., 1::2]

        # (b,1,s,d_k//2)的 1 自动广播
        rotated_even = even * cos - odd * sin
        rotated_odd = even * sin + odd * cos


        # stack(b,h,s,d_k//2,2)->flatten(b,h,s,d_k) return
        return torch.stack(
            (rotated_even,rotated_odd),dim=-1 #add new dim at the last, conbine every element at the same indices
        ).flatten(start_dim=-2) # combine the last two dim