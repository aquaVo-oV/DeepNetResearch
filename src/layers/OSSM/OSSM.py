import torch

class OSSM(torch.nn.Module):
    def __init__(self, d_model: int, d_state: int, tied: bool = False):
        
        self.tied = tied
        
        if tied:
            initial_A = torch.diag(torch.ones(d_state)) # (N, N)
            initial_B = torch.torch.ones(d_state, d_model) # (D, N)
            initial_dt = torch.torch.ones(1)
            eye = torch.eye(d_state)
        else :
            initial_A = torch.diag(torch.ones(d_state)).unsqueeze(0).broadcast_to(d_model, d_state, d_state) # (D, N, N)
            initial_B = torch.torch.ones(d_model, d_state) # (D, N)
            initial_dt = torch.torch.ones(d_model, 1, 1)
            eye = torch.eye(d_state).unsqueeze(0).broadcast_to(d_model, d_state, d_state)
        
        
        self.A = torch.nn.Parameter(initial_A)
        self.B = torch.nn.Parameter(initial_B)
        self.dt = torch.nn.Parameter(initial_dt)
        
        self.eye = eye
        
    def forward(self, u: torch.Tensor):
        # u: (B, L, D)
        
        M_IMEX_u = torch.cat([self.eye, -self.dt * self.A], dim = -1) 
        M_IMEX_l = torch.cat([self.dt*self.eye, self.eye - self.dt**2 * self.A], dim = -1)
        M_IMEX = torch.cat([M_IMEX_u, M_IMEX_l], dim = -2)
        
        if self.tied:
            Bu = torch.einsum("DN, BLD -> BLN", self.B, u)
        else :
            Bu = torch.einsum("DN, BLD -> BDLN", self.B, u)
        F_IMEX_u = self.dt * Bu
        F_IMEX_l = self.dt**2 * Bu
        F_IMEX = torch.cat([M_IMEX_u, M_IMEX_l], dim = -1) 
        
        P_u = torch.cat([self.eye, self.eye], dim = -1)
        
        
        return 
    
if __name__ == "__main__":
    M = OSSM(30, 20, False)
    pass