import torch

class TransposedBatchNorm1D(torch.nn.Module):
    def __init__(self, num_features: int,**kwargs) -> None:
        super().__init__()
        self.layer = torch.nn.BatchNorm1d(
            num_features= num_features,
            **kwargs
        )

    def forward(self, x: torch.Tensor):
        x = self.layer(x.transpose(-1, -2))
        return x.transpose(-1, -2)
