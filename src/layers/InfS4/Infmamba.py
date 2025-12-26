import torch
import math

class InfMamba(torch.nn.Module):
    def __init__(self, d_model: int, d_state: int, tied: bool = False):
        super().__init__()
        self.tied = tied
        self.d_state = d_state
        
        initial_C = 1 - 2 * torch.rand(d_state) # (D, N)
        initial_dt = math.log(10) * torch.rand(d_model) + math.log(0.001)
        initial_ds = math.log(d_model) * torch.rand(d_model, d_state) + math.log(1) # 0.1はうまくいく
        
        self.C_Net = torch.nn.Linear(d_model, d_state)
        self.C_Net.bias = torch.nn.Parameter(initial_C)
        self.dt_Net = torch.nn.Linear(d_model, d_model)
        self.dt_Net.bias = torch.nn.Parameter(initial_dt)
        self.ds_param = torch.nn.Parameter(initial_ds)
        self.positivizer = torch.exp
        
    def get_param(self, u: torch.Tensor):
        
        C = self.C_Net(u) # (B, L, N)
        dt = self.positivizer(self.dt_Net(u)) # (B, L, D)
        ds = self.positivizer(self.ds_param) # (D)
        return C, dt, ds
        
    def compute_kernel(self, u:torch.Tensor):
        # u: (B, L, D)
        
        L = u.shape[-2]
        C, dt, ds = self.get_param(u) # (B, L, N), (B, L, D), (D, N)
        t_l = torch.cumsum(dt, -2) # (B, L, D)
        s_n = torch.cumsum(ds, -1) # (D, N)
        bessel_arg = 2 * torch.sqrt(
            torch.einsum("dl, dn -> dln", t_l, s_n)
            ) # (D, L, N)
        reg = torch.exp(- 0.5 * t_l)
        kernel = torch.einsum(
            "dln, dn, bld, bld-> bld",
            torch.special.bessel_j0(bessel_arg), ds, C, reg
            ) # (B, L, D)
        
        return kernel, dt
            
        
    def forward(self, u: torch.Tensor):
        # u: (B, L, D)
        L = u.shape[-2]
        device = u.device
        kernel: torch.Tensor = self.compute_kernel(L, device) # (B, L, D)  
        
        n = 2 ** int(math.log2(2*L + 1) + 1)
        fu = torch.fft.rfft(u, n = n, dim = -2) # (B, L', D)
        fk = torch.fft.rfft(kernel, n = n, dim = -2) # (B, L', D)
        fy = torch.einsum("bld, bld -> bld", fu, fk)
        y = torch.fft.irfft(fy, n = n, dim = -2) # (D, L, N)
        
        return y [..., :L, :]
