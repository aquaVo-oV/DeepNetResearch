import torch
import math
import collections

def G(z: torch.Tensor):
    if z.dtype == torch.float64:
        thr = 0.004
        def expand(x):
            return 1 - x * (1 - x * (1 - x * (1 - 1e-5 * x) / 12) / 6) * 0.5
    elif z.dtype == torch.float32:
        thr = 0.01
        def expand(x):
            return 1 - x * (1 - x * (1 - x) / 6) * 0.5
    else :
        raise NotImplementedError
    
    def normal(x):
        y = torch.sqrt(x)
        return torch.special.bessel_j1(2 * y) / y 
    
    mask = z.abs() <= thr
    nmask = mask.logical_not()
    out = torch.empty_like(z)
    out[mask] = expand(z[mask])
    out[nmask] = normal(z[nmask])
    
    return out
    
class LInfS4R(torch.nn.Module):
    def __init__(
        self,
        d_model: int,
        d_state: int,
        initial_dt_max = 0.1,
        initial_dt_min = 0.001,        
        learnable = {}
        ):
        super().__init__()
        
        self.d_model = d_model
        self.d_state = d_state
        
        # learnableが設定されてないなら、パラメータは学習する
        learnable_default = collections.defaultdict(lambda : True)
        learnable_default.update(learnable)
        learnable = learnable_default
        
        # initial_C = 1 - 2 * torch.rand(d_model, d_state) # (D, N)
        # initial_dt_max = 1　
        # initial_ds_max = 1 のほうが良さそう
        
        LegSweight = torch.sqrt(2 * torch.arange(d_state) + 1)
        initial_phi = torch.log(LegSweight).expand(d_model, d_state).clone() # (D, N)
        initial_psi = torch.log(LegSweight).expand(d_model, d_state).clone() # (D, N)
        initial_B = LegSweight.expand(d_model, d_state).clone() # (D, N)
        initial_C = torch.randn(d_model, d_state) # * torch.sqrt(2 * torch.arange(d_state) + 1) # (D, N)
        initial_dt = math.log(initial_dt_max) * torch.rand(d_model) + math.log(initial_dt_min) # (D)
        initial_dx = math.log(1) * torch.rand(d_model) + math.log(1) # (D)
        initial_omega = math.log(0.5) * torch.ones(d_model) # (D)
        
        self.phi_param: torch.Tensor
        self.psi_param: torch.Tensor
        self.B_param: torch.Tensor
        self.C_param: torch.Tensor
        self.dt_param: torch.Tensor
        self.dx_param: torch.Tensor
        self.omega_param: torch.Tensor
        
        self.register(initial_phi, "phi_param", learnable=learnable["A"])
        self.register(initial_psi, "psi_param", learnable=learnable["A"])
        self.register(initial_B, "B_param", learnable= learnable["B"])
        self.register(initial_C, "C_param", learnable= learnable["C"])
        self.register(initial_dt, "dt_param", learnable= learnable["dt"])
        self.register(initial_dx, "dx_param",  learnable= learnable["dx"])
        self.register(initial_omega, "omega_param", learnable= learnable["omega"])
        
        self.positivizer = torch.exp
    
    def register(
            self,
            tensor: torch.Tensor,
            name: str,
            learnable: bool
            ):
        if not learnable:
            self.register_buffer(name, tensor.clone())
        else:
            self.register_parameter(name, torch.nn.Parameter(tensor.clone())) 
    
    def get_param(self):
        
        phi = self.positivizer(self.phi_param)
        psi = self.positivizer(self.psi_param)
        B = self.B_param
        C = self.C_param
        dt = self.positivizer(self.dt_param)
        dx = self.positivizer(self.dx_param)
        omega = self.positivizer(self.omega_param)
        return phi, psi, B, C, dt, dx, omega, 
        
    def compute_kernel(self, L: int, device:torch.device):
        phi, psi, B, C, dt, dx, omega = self.get_param() # (D, N), (D, N), (D, N), (D), (D), (D)
        l = torch.arange(L, device= device) # (L)
        t = torch.einsum("d, l-> dl", dt, l) # (D, L)
        ppdx = torch.einsum("dn, dn, d -> dn", phi, psi, dx)
        m = torch.einsum("dl, dn -> dln", t, ppdx) # (D, L, N)
        Gm = G(m) # (D, L, N)
        term1 = torch.einsum("dn, dn, d, dln -> ld", C, B, dx, Gm) # (L, D)
        
        # j から始まる長さDの和
        P = ppdx.cumsum(dim= -1) # (D, N)
        S = (
            P.view(self.d_model, self.d_state, 1) - P.view(self.d_model, 1, self.d_state)
        ).clamp(min=0) # (D, N, N)
        tS = torch.einsum("dl, dnm -> dlnm", t, S) # (D, l, N, N)
        GtS = G(tS) # (D, L, N, N)
        SGtS = torch.einsum("dnm, dlnm -> dlnm", S, GtS) # (D, L, N, N)
        term2_core = SGtS[..., 1:, 1:] - SGtS[..., :-1, 1:] + SGtS[..., 1:, :-1] - SGtS[..., :-1, :-1] # (D, L, N - 1, N - 1)
        shifted_cpsi = (C / psi)[..., 1:] # (D, N - 1)
        b_psi = (B / phi)[..., :-1] # (D, N - 1)
        M = torch.einsum("di, dj, dlij -> ldij", shifted_cpsi, b_psi, term2_core) # (L, D, N - 1, N - 1)
        term2 = M.tril().sum(dim=(-1, -2)) # (L, D)
        r = torch.exp(- torch.einsum("d, dl -> ld", omega, t)) * dt # (L, D)
        return (term1 + term2) * r
        
    def forward(self, u: torch.Tensor):
        # u: (B, L, D)
        L = u.shape[-2]
        device = u.device
        kernel: torch.Tensor = self.compute_kernel(L, device) # (L, D)  
                
        n = 2 ** int(math.log2(2*L + 1) + 1)
        fu = torch.fft.rfft(u, n = n, dim = -2) # (B, L', D)
    
        fk = torch.fft.rfft(kernel, n = n, dim = -2) # (L', D)
        fy = torch.einsum("bld, ld -> bld", fu, fk)
        y = torch.fft.irfft(fy, n = n, dim = -2) # (D, L, N)
        
        return y[..., :L, :]
