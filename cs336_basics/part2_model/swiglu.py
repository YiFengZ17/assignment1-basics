from cs336_basics.part2_model.linear import Linear
from cs336_basics.part2_model.silu import Silu
import torch

class SwiGLU(torch.nn.Module):
    def __init__(self,d_model,d_ff,device=None,dtype=None):
        super().__init__()
        # w2 是分支后合并的layer，用于映射回 d_model
        # w1 走 Silu， 是门，用于调节 w3
        self.w1 = Linear(d_model,d_ff,device=device,dtype=dtype)
        self.w2 = Linear(d_ff,d_model,device=device,dtype=dtype)
        self.w3 = Linear(d_model,d_ff,device=device,dtype=dtype)
        self.silu = Silu()

    def forward(self,x):
        # return (Silu(x@self.w1.T) * (x@self.w3)) @ self.w2 
        # w1 是Linear instance，不是Tensor，乘法输入x后在Linear里进行
        # gate: silu(W1@x)
        return self.w2(self.silu(self.w1(x)) * self.w3(x))

