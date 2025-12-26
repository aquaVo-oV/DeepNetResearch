import torch
import math

def simple_forward(
        A_diag: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        dt: torch.Tensor,
        u: torch.Tensor
    ):
    # Remark: not tied
    # A_diag: (D, N)
    # B: (D, N)
    # C: (D, N)
    # dt: (D)
    # u: (B, L, D)
    
    d_state = A_diag.shape[-1]
    A = A_diag.diag_embed() # (D, N, N)
    I = torch.eye(d_state, device= u.device).broadcast_to(A.shape) # (1, N, N)
    dt = dt.unsqueeze(-1).unsqueeze(-1) # (D, 1, 1)
    
    M_IMEX_u = torch.cat([I, -dt * A], dim = -1) # (D, N, 2N) 
    M_IMEX_l = torch.cat([dt*I, I - dt**2 * A], dim = -1) # (D, N, 2N)
    M_IMEX = (1+0j)*torch.cat([M_IMEX_u, M_IMEX_l], dim = -2) # (D, 2N, 2N)
    
    Bu = torch.einsum("DN, BLD -> BDLN", B, u) # (B, D, L, N)
    F_IMEX_u = dt * Bu
    F_IMEX_l = dt**2 * Bu
    F_IMEX = torch.cat([F_IMEX_u, F_IMEX_l], dim = -1).unsqueeze(-1) # (B, D, L, 2N, 1)
    
    h = torch.zeros(1, 2 * d_state, 1, device= u.device, dtype= torch.cfloat) # (1, 2N, 1)
    ubF = torch.unbind(F_IMEX, dim = -3) # (B, D, 2N, 1) x L
    hstate = torch.stack([h := M_IMEX @ h + iF for iF in ubF], dim = -3) # (B, D, L, 2N, 1)
    z = hstate[..., d_state:, 0] # (B, D, L, N)
    y = torch.einsum("DN, BDLN -> BLD", C, z).real # (B, L, D)
    
    return y # (B, L, D)
    

def scan_forward():
    pass 

def diagonal_forward(
        A_diag: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        dt: torch.Tensor,
        u: torch.Tensor
    ):
    # Remark: not tied
    # A_diag: (D, N)
    # B: (D, N)
    # C: (D, N)
    # dt: (D)
    # u: (B, L, D)
    L = u.shape[-2]
    N = A_diag.shape[-1]
    D = A_diag.shape[-2]
    
    # I_diag = torch.ones(N) # (N)
    Re = 1 - 0.5 * dt^2 * A_diag # (D, N) (1 ~~ I)
    Im = torch.sqrt(Re * Re - 1) # (D, N)
    Lambda_1 = Re + Im # (D, N)
    Lambda_2 = Re - Im # (D, N)
    dtA = dt * A_diag # (D, N)
    dtAinv = torch.reciprocal(dtA) # (D, N)
    
    nLambda_1 = torch.pow(Lambda_1, torch.arange(L).view(-1, 1, 1)) # (L, D, N)
    nLambda_2 = torch.pow(Lambda_2, torch.arange(L).view(-1, 1, 1)) # (L, D, N)
    
    P_11 = 1 # ()
    P_12 = 1 # ()
    P_21 = (1 - Lambda_1) * dtAinv # (L, D, N)
    P_22 = (1 - Lambda_2) * dtAinv # (L, D, N)
    
    # GPT参照-2025年5月29日
    Pinv_11 = (2*Im).reciprocal() * (1 - Lambda_2) # (D, N)
    Pinv_21 = (2*Im).reciprocal() * (Lambda_1 - 1) # (D, N)
    Pinv_12 = - (2*Im).reciprocal() * dtA # (D, N)
    Pinv_22 = (2*Im).reciprocal() * dtA # (D, N)
            
    nM_11 = P_11 * nLambda_1 * Pinv_11 + P_12 * nLambda_2 * Pinv_21 # (L, D, N)
    nM_21 = P_21 * nLambda_1 * Pinv_11 + P_22 * nLambda_2 * Pinv_21 # (L, D, N)
    nM_12 = P_11 * nLambda_1 * Pinv_12 + P_12 * nLambda_2 * Pinv_22 # (L, D, N)
    nM_22 = P_21 * nLambda_1 * Pinv_12 + P_22 * nLambda_2 * Pinv_22 # (L, D, N)
    
    
    
    torch.einsum()
    
    


class OSSM(torch.nn.Module):
    def __init__(self, d_model: int, d_state: int, tied: bool = False):
        super().__init__()
        self.tied = tied
        self.d_state = d_state
        
        if tied:
            initial_A = torch.rand(d_state) # (N)
            initial_B_re = torch.torch.rand(d_model, d_state) # (D, N)
            initial_B_im = torch.torch.rand(d_model, d_state) # (D, N)
            initial_C_re = torch.torch.rand(d_model, d_state) # (D, N)
            initial_C_im = torch.torch.rand(d_model, d_state) # (D, N)
            initial_dt = 0.01 * torch.torch.rand(1) # ()
        else :
            initial_A = torch.rand(d_state).broadcast_to(d_model, d_state) # (D, N)
            initial_B_re = math.sqrt(1 / d_state) * torch.torch.rand(d_model, d_state) # (D, N)
            initial_B_im = math.sqrt(1 / d_state) * torch.torch.rand(d_model, d_state) # (D, N)
            initial_C_re = math.sqrt(1 / d_state) * torch.torch.rand(d_model, d_state) # (D, N)
            initial_C_im = math.sqrt(1 / d_state) * torch.torch.rand(d_model, d_state) # (D, N)
            initial_dt = 0.01 * torch.torch.rand(d_model) # (D)
        
        
        self.A_param = torch.nn.Parameter(initial_A)
        self.B_re_param = torch.nn.Parameter(initial_B_re)
        self.B_im_param = torch.nn.Parameter(initial_B_im)
        self.C_re_param = torch.nn.Parameter(initial_C_re)
        self.C_im_param = torch.nn.Parameter(initial_C_im)
        
        self.dt_param = torch.nn.Parameter(initial_dt)
        self.positiviser = torch.exp
        
    def get_param(self):
        A_diag = self.positiviser(self.A_param)
        dt = self.positiviser(self.dt_param)
        B = self.B_re_param + 1j * self.B_im_param 
        C = self.C_re_param + 1j * self.C_im_param
        return A_diag, B, C, dt
        
    def forward(self, u: torch.Tensor):
        # u: (B, L, D)
        A_diag, B, C, dt = self.get_param()
        if self.tied:
            raise NotImplementedError("Tied forward hasn't been implemented yet.")
        else :
            y = simple_forward(A_diag, B, C, dt, u)
        return y
    
if __name__ == "__main__":
    M = OSSM(30, 20, False)
    pass