

import torch


class Concat(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        
    def forward(self, *args: torch.Tensor):
        return torch.cat(args, self.dim)