import torch

@torch.no_grad
def sample_from_circle_uniform(samplesize: int, device: torch.device = None):
    x = 2 * torch.rand(samplesize, requires_grad= True, device= device) - 1.
    y = 2 * torch.rand(samplesize, requires_grad= True, device= device) - 1.
    pos = torch.where(x**2 + y**2 < 1)
    x = x[pos]
    y = y[pos]
    return torch.stack([x, y], dim=-1)
    
    