import torch

class Embedding(torch.nn.Module):
    def __init__(self,num_embedding,embedding_dim,device=None,dtype=None):
        super().__init__()
        vocab = torch.empty(num_embedding,embedding_dim,device=device,dtype=dtype)
        self.vocab = torch.nn.Parameter(vocab)
        torch.nn.init.trunc_normal_(self.vocab,mean=0,std=1,a=-3,b=3)

    def forward(self, token_ids):
        
        #vector_vocab = []
        #for token_id in token_ids:
        #    vector_vocab.append(self.vocab[token_id])
        #return vector_vocab
        # This way returns a tensor list
        return self.vocab[token_ids]
