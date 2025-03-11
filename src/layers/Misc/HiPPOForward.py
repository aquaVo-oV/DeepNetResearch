from turtle import forward
import torch
import numpy as np

def getHiPPOMatrix(N: int, dx:float = 1, k:float = -1):
    # Give A, B GeneralizedHiPPOMatrix.
    
    dtype = torch.float
    i = np.arange(N, dtype=np.float64)
    col, row = np.meshgrid(i, i)
    r = 2 * (i*dx) + 1
    A_o = - dx * np.sqrt(r)[np.newaxis, :] * np.sqrt(r)[:, np.newaxis]
    dA = np.where(row >= col, A_o, 0)
    rd = -dx *(r - k) / 2
    dd = np.diag(dx*np.sqrt(r)*np.sqrt(r) + rd)
    E = dA + dd
    F = np.sqrt(r)
    F = F.copy()
    
    E = torch.as_tensor(E, dtype=dtype) # (N, N)
    F = torch.as_tensor(F, dtype=dtype) # (N)

    return E, F

class HiPPOForward(torch.nn.Module):
    def __init__(self, num_features: int):
        super().__init__()
        
        A_hippo, B_hippo = getHiPPOMatrix(num_features)
        
        self.hippo :torch.Tensor
        self.register_buffer("hippo", A_hippo)
        
    def forward(self, x: torch.Tensor):
        # x: (..., dim)
        # return: (..., dim)
        return torch.einsum("ij, ...j->...i", self.hippo, x)
        
        
    
        