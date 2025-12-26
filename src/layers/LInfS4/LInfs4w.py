import torch
import math
import collections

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
        initial_a = torch.log(LegSweight).expand(d_model, d_state).clone() # (D)
        initial_g = torch.log(LegSweight).expand(d_model, d_state).clone() # (D, N)
        initial_w = LegSweight.expand(d_model, d_state).clone() # (D, N)
        initial_dt = math.log(initial_dt_max) * torch.rand(d_model) + math.log(initial_dt_min) # (D)
        initial_deta = math.log(1) * torch.rand(d_model) + math.log(1) # (D)
        initial_dy = math.log(1) * torch.rand(d_model) + math.log(1) # (D)
        initial_omega = math.log(0.5) * torch.ones(d_model) # (D)
        
        self.g_param: torch.Tensor
        self.w_param: torch.Tensor
        self.a_param: torch.Tensor 
        self.dt_param: torch.Tensor       
        self.dy_param: torch.Tensor
        self.omega_param: torch.Tensor
        
        self.register(initial_g, "g_param", learnable=learnable["g"])
        self.register(initial_w, "w_param", learnable= learnable["w"])
        self.register(initial_a, "a_param", learnable= learnable["a"])
        self.register(initial_dt, "dt_param", learnable= learnable["dt"])
        self.register(initial_dy, "dy_param",  learnable= learnable["dy"])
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
        
        a = self.positivizer(self.a_param)
        g = self.positivizer(self.g_param)
        w = self.positivizer(self.w_param)
        dt = self.positivizer(self.dt_param)
        dy = self.positivizer(self.dy_param)
        omega = self.positivizer(self.omega_param)
        return a, g, w, dt, dy, omega
        
    def compute_kernel(self, L: int, device:torch.device):
        # dy = detaを仮定
        a, g, w, dt, dy, dx, omega = self.get_param() # (D), (D, N), (D, N), (D), (D), (D)
        t = torch.einsum("d, l-> dl", dt, torch.arange(L, device= device)) # (D, L)
        y = torch.einsum("d, n-> dn", dy, torch.arange(self.d_state, device= device)) # (d, N)
        
        Gy = G(torch.einsum("dl, dn -> dln", t, y)) # (D, L, N)
        dGy = torch.einsum("dln, d -> dln", Gy, dy)
        n = 2 ** int(math.log2(2*self.d_state + 1) + 1) 
        fG = torch.fft.rfft(dGy, n = n, dim = -1) # (D, L, N')
        fg = torch.fft.rfft(g, n = n, dim = -1) # (D, N')
        Gg = torch.fft.irfft(torch.einsum("dln, dn -> dln", fG, fg), n = n, dim = -1)[..., :self.d_state] # (D, L, N)
        wGg = torch.einsum("dln, dn, deta -> dl", w, Gg, dy)
        
        term2 = torch.einsum("dn, dn, d, dln -> l", C, B, dx, G) # (L, D)
        
        
        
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
