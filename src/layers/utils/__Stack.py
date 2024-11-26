

import torch


class Stack(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        
    def forward(self, *args: torch.Tensor):
        return torch.stack(args, self.dim)