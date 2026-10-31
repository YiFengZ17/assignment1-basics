import torch

class Linear(torch.nn.Module):
    def __init__(self,in_features, out_features,device=None, dtype=None):
        super().__init__()
        W = torch.empty(out_features,in_features,device=device,dtype=dtype)
        # 注册为可训练参数
        self.W = torch.nn.Parameter(W)
        # truncated normal distribution
        std = (2 / (in_features + out_features)) ** 0.5
        torch.nn.init.trunc_normal_(self.W,mean=0,std=std,a=-3*std, b=3*std)

    def forward(self, x):
        return x @ self.W.T
