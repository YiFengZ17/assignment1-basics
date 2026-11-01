import torch
from einops import einsum
from cs336_basics.part2_model.softmax import softmax

def scaled_dot_product_attention(Q,K,V,mask=None):
    d_k = Q.shape[-1]

    scores = einsum(Q,K, "... q d, ... k d -> ... q k") / (d_k ** 0.5)
    # 如果有掩码，把对应位置变为负无穷，本次作业下三角mask=True表示可以关注
    if mask is not None:
        scores = scores.masked_fill(~mask,float("-inf"))
    
    weights = softmax(scores,dim=-1)
    return einsum(weights,V, "... q k, ... k v -> ... q v")

    