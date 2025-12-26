import torch
import math

class InfS4(torch.nn.Module):
    def __init__(
        self,
        d_model: int,
        d_state: int,
        initial_dt_max = 0.1,
        initial_dt_min = 0.001,
        act: bool = True
        ):
        super().__init__()
        
        self.d_state = d_state
        self.act = act
        # initial_C = 1 - 2 * torch.rand(d_model, d_state) # (D, N)
        # initial_dt_max = 1　
        # initial_ds_max = 1 のほうが良さそう
        
        initial_C = torch.randn(d_model, d_state) # (D, N)
        initial_dt = math.log(initial_dt_max) * torch.rand(d_model) + math.log(initial_dt_min)
        initial_ds = math.log(1) * torch.rand(d_model) + math.log(1) 
        
        self.C_param = torch.nn.Parameter(initial_C)
        self.dt_param = torch.nn.Parameter(initial_dt)
        self.register_buffer("ds_param", initial_ds)
        # self.ds_param = torch.nn.Parameter(initial_ds)
        self.positivizer = torch.exp
        
    def get_param(self):
        C = self.C_param
        dt = self.positivizer(self.dt_param)
        ds = self.positivizer(self.ds_param)
        return C, dt, ds
        
    def compute_kernel(self, L: int, device:torch.device):
        C, dt, ds = self.get_param() # (D, N), (D), (D)
        l = torch.arange(L, device= device) # (L)
        n = torch.arange(self.d_state, device= device) # (N)
        t_l = torch.einsum("d, l-> dl", dt, l) # (D, L)
        s_n = torch.einsum("d, n-> dn", ds, n) # (D, N)
        chi_n = s_n * s_n + s_n
        bessel_arg = 2 * torch.sqrt(
            torch.einsum("dl, dn -> dln", t_l, chi_n)
            ) # (D, L, N)
        C = C * (2 * s_n + 1)
        reg = torch.exp(- 0.5 * t_l)
        kernel = torch.einsum(
            "dln, d, d, dn, dl -> ld",
            torch.special.bessel_j0(bessel_arg), ds, dt, C, reg
            ) # (L, D)
        
        return kernel
    
    def compute_activate(self, L: int):
        C, dt, ds = self.get_param() # (D, N), (D), (D)
        return -0.5 * torch.exp(
            torch.einsum("l, d -> ld", - torch.arange(L, device = dt.device), dt)
            ) * dt
            
        
    def forward(self, u: torch.Tensor):
        # u: (B, L, D)
        L = u.shape[-2]
        device = u.device
        kernel: torch.Tensor = self.compute_kernel(L, device) # (L, D)  
                
        n = 2 ** int(math.log2(2*L + 1) + 1)
        fu = torch.fft.rfft(u, n = n, dim = -2) # (B, L', D)
        
        if self.act:
            act = self.compute_activate(L)
            actf = torch.fft.rfft(act, n = n, dim = -2) + 1
            fu = fu * actf
        
        fk = torch.fft.rfft(kernel, n = n, dim = -2) # (L', D)
        fy = torch.einsum("bld, ld -> bld", fu, fk)
        y = torch.fft.irfft(fy, n = n, dim = -2) # (D, L, N)
        
        return y [..., :L, :]
