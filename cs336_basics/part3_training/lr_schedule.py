import math

def get_lr_cosine_schedule(
    it,
    max_learning_rate,
    min_learning_rate,
    warmup_iters, # warmup ends bound
    cosine_cycle_iters, # cos ends bound
):
    if it < warmup_iters:
        return it * max_learning_rate / warmup_iters
    elif warmup_iters <= it <= cosine_cycle_iters:
        cos = math.cos(math.pi * ((it - warmup_iters) / (cosine_cycle_iters - warmup_iters)))
        return min_learning_rate + (1 + cos)*(max_learning_rate-min_learning_rate)/2
    else:
        return min_learning_rate