import torch 
from src.layers.CustomizeS4.CustomizeS4 import S4Layer

class Ham(torch.nn.Module):
    def __init__(self, d_model, d_state):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.hammer = S4Layer(
            d_model = d_model,
            d_state= d_state,
            seq_first = True,
        )
        
        
    def forward(self, x: torch.Tensor):
        # x: (B, L, D)
        x