import torch
def get_batch(dataset, batch_size,context_len,device):
    inputs = [[0] * context_len for _ in range(batch_size)]
    targets = [[0] * context_len for _ in range(batch_size)] 
    for i in range(batch_size):
        # 1 element 1-dim tensor -> int
        start = torch.randint(0,len(dataset)-context_len,(1,)).item() 
        for j in range(context_len):
            inputs[i][j] = dataset[start + j]
            targets[i][j] = dataset[start + j + 1]
    inputs = torch.tensor(inputs,dtype=torch.long,device=device)
    targets = torch.tensor(targets,dtype=torch.long,device=device)
    return (inputs,targets)

