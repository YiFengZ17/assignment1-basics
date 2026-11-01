import torch

def cross_entropy(logits,targets):
    m = torch.max(logits,dim=-1,keepdim=True).values
    shifted = logits - m # (batch,seq_len,vocab_size)
    exp_shifted = torch.exp(shifted)
    log_sum_exp = torch.log(exp_shifted.sum(dim=-1))# (batch,seq_len)

    # 沿维度按index取值
    target_scores = shifted.gather(
        dim=-1,
        index=targets.unsqueeze(-1),# gather要求二者维数相同 targets(batch,seq_len)->(batch,seq_len,1)
    ).squeeze(-1)

    loss = log_sum_exp - target_scores
    return loss.mean()