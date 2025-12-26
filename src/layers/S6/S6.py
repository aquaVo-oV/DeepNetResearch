import torch
import numpy as np

def getGeneralizedHiPPOMatrix(
        N: int,
        dx:float = 1.0,
        k:float = 1.0,
        a = lambda x: 2*x + 1
    ):
    # Give A, B GeneralizedHiPPOMatrix.
    
    dtype = torch.float
    i = np.arange(N, dtype=np.float64)
    col, row = np.meshgrid(i, i)
    r = a(i*dx)
    A_o = - dx * np.sqrt(r)[np.newaxis, :] * np.sqrt(r)[:, np.newaxis]
    dA = np.where(row >= col, A_o, 0)
    rd = -dx *(r - k) / 2
    dd = np.diag(dx*np.sqrt(r)*np.sqrt(r) + rd)
    E = dA + dd
    F = np.sqrt(r)
    F = F.copy()
    
    E = torch.as_tensor(E, dtype=dtype) # (N, N)
    F = torch.as_tensor(F, dtype=dtype) # (N)
    
    return E

class S6(torch.nn.Module):
    
    def __init__(self, d_model: int, d_state: int):
        super().__init__()
        
        self.d_model = d_model
        self.d_state = d_state
        
        self.b_net = torch.nn.Linear(self.d_model, self.d_state)
        self.c_net = torch.nn.Linear(self.d_model, self.d_state)
        self.dt_net = torch.nn.Linear(self.d_model, self.d_model)
        
        self.positiviser = torch.nn.functional.softplus
        self.positiviser_inv = lambda x: torch.log(torch.exp(x) - 1)
        
        self.A_param = torch.nn.Parameter(self.A_initial_param().broadcast_to(d_model, d_state, d_state))
        
        
    def A_initial_param(self):
        HiPPO = getGeneralizedHiPPOMatrix(self.d_state)
        return self.positiviser_inv(-HiPPO)
        
    @property
    def A_value(self) -> torch.Tensor:
        return -self.positiviser(self.A_param)
    
    def forward(self, x: torch.Tensor):
        # x: (B, L, D)
        
        u = x.unsqueeze(-1).unsqueeze(-1) # (B, L, D, 1, 1)
        eye = torch.eye(self.d_state, device= x.device) # (N, N)
        A = self.A_value # (N, N)
        B = torch.unsqueeze(self.b_net(x), -2).unsqueeze(-1) # (B, L, 1, N, 1)
        C = torch.unsqueeze(self.c_net(x), -2).unsqueeze(-2) # (B, L, 1, 1, N)
        dt = torch.unsqueeze(0.01 * self.positiviser(self.dt_net(x)), -1).unsqueeze(-1) # (B, L, D, 1, 1)
        
        dA = torch.linalg.inv(eye - dt * A) @ (torch.eye(self.d_state, device= x.device) + dt * A) # (B, L, D, N, N)
        dB = torch.linalg.inv(eye - dt * A) @ (dt * B) # (B, L, D, N, 1)
        
        h = torch.zeros(self.d_state, 1, device= x.device) # (N, 1)
        ubA = torch.unbind(dA, -4) # (B, D, N, N) x L
        ubu = torch.unbind(u, -4) # (B, D, 1, 1) x L 
        ubB = torch.unbind(dB, -4)  # (B, D, N, 1) x L
        h = torch.stack([h := iA @ h + iB @ iu for iA, iu, iB in zip(ubA, ubu, ubB)], dim = -4) # (B, D, N, 1) x L -> (B, L, D, N, 1)
        Ch = (C @ h).squeeze(-1).squeeze(-1) # (B, L, D, 1, 1) -> (B, L, D)
        
        return Ch
        
        
        
        
        
        
        
        
