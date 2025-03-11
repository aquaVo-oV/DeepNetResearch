from turtle import forward
import torch 

class BatchWeight(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        
    def forward(self, x: torch.Tensor):
        # x: (B, L_1, ..., L_n, D)
        r = x.norm(p=2, dim=-1, keepdim= True) # x: (B, L_1, ..., L_n, 1)
        n = x / r
        R = r / (1 + r)
        d = R * n # \in D^n