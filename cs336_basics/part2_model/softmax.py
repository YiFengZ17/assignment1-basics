import torch

def softmax(x,dim):
    m = torch.max(x,dim=dim,keepdim=True).values # max return index
    exp_shifted_x = torch.exp(x - m)
    p = exp_shifted_x / exp_shifted_x.sum(dim=dim,keepdim=True)
    return p