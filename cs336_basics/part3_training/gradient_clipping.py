import torch


@torch.no_grad()
def gradient_clipping(parameters, max_l2_norm):
    grads = [p.grad for p in parameters if p.grad is not None]

    if not grads:
        return

    # 所有参数梯度的整体 L2 范数
    total_norm = torch.sqrt(
        sum(grad.square().sum() for grad in grads)
    )

    if total_norm > max_l2_norm:
        scale = max_l2_norm / (total_norm + 1e-6)

        for grad in grads:
            grad *= scale