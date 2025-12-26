
import torch
import math

class CausalConv2D(torch.nn.Module):
    def __init__(self, d_model: int, d_state: list[int]):
        super().__init__()
        
        self.d_model = d_model
        self.d_state = d_state
        
        initial_C = 1 - 2 * torch.rand(d_model, d_state[0], d_state[1]) # (D, N1, N2)
        initial_dt = math.log(10) * torch.rand(2, d_model) + math.log(0.01) # (2, D)
        initial_ds = math.log(10) * torch.rand(2, d_model) + math.log(1) # (2, D, n)
        
        self.C_param = torch.nn.Parameter(initial_C)
        self.dt_param = torch.nn.Parameter(initial_dt)
        self.ds_param = torch.nn.Parameter(initial_ds)
        self.positivizer = torch.exp
        
    def get_param(self):
        
        C = self.C_param
        dt = self.positivizer(self.dt_param)
        ds = self.positivizer(self.ds_param)
        return C, dt, ds
        
    def compute_kernel(self, L: list[int]):
        C, dt, ds = self.get_param() # (D, N1, N2), (2, D), (2, D)
        device = C.device
        l1 = torch.arange(L[0], device= device) # (L1)
        l2 = torch.arange(L[1], device= device) # (L2)
        n1 = torch.arange(self.d_state[0], device= device) # (N1)
        n2 = torch.arange(self.d_state[1], device= device) # (N2)
        t1 = torch.einsum("d, l-> dl", dt[0], l1) # (D, L1)
        t2 = torch.einsum("d, l-> dl", dt[1], l2) # (D, L2)
        s1 = torch.einsum("d, n-> dn", ds[0], n1) # (D, N1)
        s2 = torch.einsum("d, n-> dn", ds[1], n2) # (D, N2)
        bessel1 = torch.special.bessel_j0(
            2 * torch.sqrt(torch.einsum("dl, dn -> dln", t1, s1)) 
            ) # (D, L1, N1)
        bessel2 = torch.special.bessel_j0(
            2 * torch.sqrt(torch.einsum("dl, dn -> dln", t2, s2))
            ) # (D, L2, N2)
        reg1 = torch.exp(- 0.5 * t1) # (D, L1)
        reg2 = torch.exp(- 0.5 * t2) # (D, L2)
        kernel = torch.einsum(
            "dnm, dln, dkm, dl, dk, d, d, d, d-> lkd",
            C, bessel1, bessel2, reg1, reg2, ds[0], ds[1], dt[0], dt[1]
            ) # (L1, L2, D)
        
        return kernel
            
        
    def forward(self, u: torch.Tensor):
        # u: (B, L1, L2, D)
        L = (u.shape[-3], u.shape[-2])
        kernel: torch.Tensor = self.compute_kernel(L) # (D, L1, L2)  
        
        s1 = 2 ** int(math.log2(2*L[0] + 1) + 1)
        s2 = 2 ** int(math.log2(2*L[1] + 1) + 1)
        s = [s1, s2]
        fu = torch.fft.rfft2(u, s = s, dim = [-3, -2]) # (B, L1', L2', D)
        fk = torch.fft.rfft2(kernel, s = s, dim = [-3, -2]) # (L1', L2, D)
        fy = torch.einsum("blkd, lkd -> blkd", fu, fk) # (B, L1', L2', D)
        y = torch.fft.irfft2(fy, s = s, dim = [-3, -2]) # (D, L1, L2', N)
        
        return y [..., :L[0], :L[1], :]
