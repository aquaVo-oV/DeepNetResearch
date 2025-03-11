        
import torch
from torch.utils.data.dataloader import Dataset

class EITExampleDataset(Dataset):
    # This is dummy dataset.
    def __init__(self) -> None:
        self.length = 1200
        super().__init__()
        
    def __len__(self):
        return self.length
        
    def __getitem__(self, index):
        u_bd = torch.rand(64)
        f_bd = torch.rand(64)
        theta = 2*torch.pi*torch.arange(64) / 64
        bound = torch.stack([torch.cos(theta), torch.sin(theta)], dim= -1)
        
        return f_bd.detach(), u_bd.detach(), bound.detach()