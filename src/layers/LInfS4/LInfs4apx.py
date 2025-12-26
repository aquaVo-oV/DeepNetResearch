import torch
import math
import collections

torch.profiler

"""
def G(z: torch.Tensor):
    # J_1(2 sqrt(z)) / sqrt(z) を計算
    # 2 * (J_1(2 sqrt(z)) / 2sqrt(z)) として、arg = 2sqrt(z)
    
    arg = 2 * torch.sqrt(z)
    J_0 = torch.special.bessel_j0(arg)
    J_1 = torch.special.bessel_j1(arg)
    DJ_1 = torch.autograd.grad(
        J_1, arg,
        create_graph= True
    )
    J_1_z = J_0 - DJ_1
    out = 2 * J_1_z
    
    return out
   
""" 

def G(z: torch.Tensor, eps: float = 1e-12):
    # G(z) = J1(2 sqrt(z)) / sqrt(z)
    z = z.clamp_min(0)
    x = 2.0 * torch.sqrt(z + eps)           # x = 2 sqrt(z)
    J1 = torch.special.bessel_j1(x)
    # 安定化: x ≈ 0 では 2*J1(x)/x → 1 - x^2/8 + ...
    small = x < 1e-4
    out = torch.empty_like(x)
    out[~small] = 2.0 * J1[~small] / x[~small]
    # 2*J1(x)/x の 2次までの展開
    xs = x[small]
    out[small] = 1.0 - xs*xs/8.0
    return out

class LInfS4apx(torch.nn.Module):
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
        
        self.positivizer = torch.exp
        
        LegSweight = 2 * torch.arange(d_state) + 1.0
        initial_chi2 = torch.log(LegSweight).expand(d_model, d_state).clone() # (D, N)
        initial_B = LegSweight.expand(d_model, d_state).clone() # (D, N)
        initial_C = torch.randn(d_model, d_state) * torch.sqrt(LegSweight) # (D, N)
        initial_dt = (math.log(initial_dt_max) - math.log(initial_dt_min)) * torch.rand(d_model) + math.log(initial_dt_min) # (D)
        initial_dx = math.log(1) * torch.rand(d_model) + math.log(1) # (D)
        initial_omega = math.log(0.5) * torch.ones(d_model) # (D)
        
        self.chi2_param: torch.Tensor
        self.B_param: torch.Tensor
        self.C_param: torch.Tensor
        self.dt_param: torch.Tensor
        self.dx_param: torch.Tensor
        self.omega_param: torch.Tensor
        self.mask: torch.Tensor
        
        self.register(initial_chi2, "chi2_param", learnable=learnable["A"])
        self.register(initial_B, "B_param", learnable= learnable["B"])
        self.register(initial_C, "C_param", learnable= learnable["C"])
        self.register(initial_dt, "dt_param", learnable= learnable["dt"])
        self.register(initial_dx, "dx_param",  learnable= learnable["dx"])
        self.register(initial_omega, "omega_param", learnable= learnable["omega"])
        
        mask = torch.tril(torch.ones(self.d_state, self.d_state, requires_grad= True), diagonal=-1)
        self.register(mask, "mask", learnable=False)
    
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
        chi2 = self.positivizer(self.chi2_param)
        B = self.B_param
        C = self.C_param
        dt = self.positivizer(self.dt_param)
        dx = self.positivizer(self.dx_param)
        omega = self.positivizer(self.omega_param)
        return chi2, B, C, dt, dx, omega
        
    def compute_kernel(self, L: int, device:torch.device):
        # T = (var) L in comment.
        chi2, B, C, dt, dx, omega = self.get_param() # (D, N), (D, N), (D), (D), (D)
        l = torch.arange(L, device= device) # (T)
        t = torch.einsum("d, t-> dt", dt, l) # (D, T)
        X = chi2.cumsum(dim = -1)
        M1 = G(
            torch.einsum(
                "dt, dkl, d -> dtkl",
                t, 
                X.unsqueeze(-1) - X.unsqueeze(-2), 
                dx
                )
            )
        M2 = torch.einsum(
            "dtkl, d, d, kl -> dtkl",
            M1, dx, dx, self.mask
        )
        term1 = - torch.einsum(
            "dk, dl, dtkl, dt -> td",
            B,
            C, 
            M2.cumsum(dim = -1),
            t
        )
        N1 = G(
            torch.einsum(
                "dt, dk, d -> dtk",
                t, chi2, dx
            )
        )
        term2 = torch.einsum(
            "dk, dk, dtk, d -> td",
            B, C, N1, dx
        )
        ot = torch.einsum(
            "d, dt -> td",
            omega, t
        )
        reduce = torch.exp(-ot)
        
        return reduce * (term1 + term2) # (T, D)
        
    def forward(self, u: torch.Tensor):
        # u: (B, L, D)
        L = u.shape[-2]
        device = u.device
        kernel: torch.Tensor = self.compute_kernel(L, device) # (L, D)  
        
        n = 2 ** int(math.log2(2*L + 1) + 1)
        fu = torch.fft.rfft(u, n = n, dim = -2) # (B, L', D)
    
        fk = torch.fft.rfft(kernel, n = n, dim = -2) # (L', D)
        fy = torch.einsum("bld, ld -> bld", fu, fk)
        y = torch.fft.irfft(fy, n = n, dim = -2) # (B, L, D)
        
        return y[..., :L, :]
