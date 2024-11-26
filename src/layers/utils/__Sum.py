import torch

class Sum(torch.nn.Module):
    def __init__(self, dim: int, keepdim:bool = False) -> None:
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim
        
    def forward(self, x: torch.Tensor):
        return x.sum(dim=self.dim, keepdim= self.keepdim)