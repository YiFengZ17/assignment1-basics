import torch
import math

class SGD(torch.optim.Optimizer):
    def __init__(self,params,lr=1e-3):
        if lr < 0:
            raise ValueError("lr can't be negative")

        defaults = {"lr":lr}
        super().__init__(params,defaults={"lr":lr})

    @torch.no_grad()
    def step(self,closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]
                t = state.get("t",0)

                step_lr = lr / math.sqrt(t+1)
                p -= step_lr * p.grad
                state["t"]  = t+1
        return loss

class AdamW(torch.optim.Optimizer):
    def __init__(self,params,lr = 1e-3,
                    betas = (0.9,0.999),eps=1e-8,weight_decay=0.01,):
        defaults = {
            "lr":lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
        }
        super().__init__(params,defaults)

    @torch.no_grad()
    def step(self,closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta1,beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["t"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                state["t"] += 1
                t = state["t"]
                m = state["m"]
                v = state["v"]
                # weight decay
                p -= lr * weight_decay * p

                # update m,v
                m = beta1 * m + (1 - beta1) * grad
                v = beta2 * v + (1 - beta2) * grad ** 2

                state["m"] = m
                state["v"] = v
                
                # update the p
                step_lr = lr * math.sqrt(1 - beta2 ** t) / (1 - beta1 ** t)
                p -= step_lr * m / (torch.sqrt(v) + eps)





if __name__ == "__main__":
    torch.manual_seed(0)
    initial_weights = 5 * torch.randn(10, 10)

    for lr in [1, 10, 100, 1000]:
        weights = torch.nn.Parameter(initial_weights.clone())
        optimizer = SGD([weights], lr=lr)

        print(f"\nlr = {lr}")

        for t in range(10):
            optimizer.zero_grad()
            loss = weights.square().mean()
            loss.backward()
            optimizer.step()

            print(f"step={t}, loss={loss.item():.6g}")