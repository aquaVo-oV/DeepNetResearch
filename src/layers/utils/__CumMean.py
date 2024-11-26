import torch

class CumMean(torch.nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
    def forward(self, x: torch.Tensor):
        if self.dim < 0:
            dim = x.ndim + self.dim
        denom = 1 + torch.arange(
            x.shape[dim], device= x.device
            ).view(
            x.shape[dim], *(1 for _ in range(x.ndim - dim - 1))
            )
        return x.cumsum(dim=dim) / denom
