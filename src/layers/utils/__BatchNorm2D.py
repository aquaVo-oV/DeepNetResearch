import torch

class TransposedBatchNorm2D(torch.nn.Module):
    def __init__(self, num_features: int,**kwargs) -> None:
        super().__init__()
        self.layer = torch.nn.BatchNorm2d(
            num_features= num_features,
            **kwargs
        )

    def forward(self, x: torch.Tensor):
        x = self.layer(x.transpose(-1, -3))
        return x.transpose(-1, -3)
