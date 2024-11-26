import torch

class LinearGLU(torch.nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(in_features=d_model, out_features= 2*d_model)
        self.glu = torch.nn.GLU()
    
    def forward(self, x: torch.Tensor):
        y = self.glu(self.linear(x))
        
        return y  