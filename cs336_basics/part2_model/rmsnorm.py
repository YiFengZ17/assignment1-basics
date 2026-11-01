import torch
class RMSnorm(torch.nn.Module):
    def __init__(self,d_model,eps=1e-5,device=None,dtype=None):
        super().__init__()
        self.eps = eps
        # scale parameter
        gain = torch.ones(d_model, device=device,dtype=dtype)
        self.gain = torch.nn.Parameter(gain)

    def forward(self, x):
        in_dtype = x.dtype
        x = x.to(torch.float32)

        rms = torch.sqrt(
            x.square().mean(dim=-1,keepdim=True) + self.eps
        )
        res = (x / rms) * self.gain
        return res.to(in_dtype)


