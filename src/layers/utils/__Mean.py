import torch

class Mean(torch.nn.Module):
    def __init__(self, dim, keepdim: bool = False) -> None:
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim
        
    def forward(self, x: torch.Tensor):
        return x.mean(dim=self.dim, keepdim= self.keepdim)