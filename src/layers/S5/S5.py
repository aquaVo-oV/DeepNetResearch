import torch, einops
import collections, math
import numpy as np

class simpleS5(torch.nn.Module):

    def __init__(
            self,
            # need
            d_model: int,
            d_state: int,
            # delta optional
            dt_range: tuple = (0.001, 0.1),
            dt_tie: bool = True,
            # transform optional
            learnable: dict = {},
            positiviser_name: str = "nexp",
            reg_tied:bool = True
            ):
        # Simple C initialization
        
        # if dt_tie = True, dt_range = (dt, dt) and learnable = false this means dt fixed by dt
        
        super().__init__()
        
        self.dtype = torch.float
        self.cdtype = torch.cfloat
        
        self.d_model = d_model
        self.d_state = d_state
        self.dt_range = dt_range
        self.dt_tie = dt_tie 
        
        self.learnable = learnable
        
        self.positiviser = transform_reg[positiviser_name]
        self.positiviser_inv = inv_transform_reg[positiviser_name]

        # learnableが設定されてないなら、パラメータは学習する
        learnable_default = collections.defaultdict(lambda : True)
        learnable_default.update(learnable)
        learnable = learnable_default
        
        
        initial_norm = torch.ones()
        initial_diag_imag = initial_norm * (2 * torch.arange(0, d_state) + 1).reciprocal()
        
        if reg_tied:
            initial_diag_real = 0.5 * torch.ones()
        else :
            initial_diag_real = 0.5 * torch.ones(d_state)
            
        initial_B = einops.repeat(B, "n -> n d", d = d_model)
        
        initial_C = torch.randn(
            self.d_model,
            (self.d_state + 1)// 2,
            dtype=self.cdtype
        )
        
        initial_BC = initial_B * initial_C
        
        
    
        initial_dt_param = torch.rand() * (
            math.log(dt_range[1]) - math.log(dt_range[0])
        ) + math.log(dt_range[0])
        
        # typing
        self.diag_param_real: torch.Tensor
        self.diag_param_imag: torch.Tensor
        self.BC_param: torch.Tensor
        self.dt_param: torch.Tensor

        # register
        self.register(self.positiviser_inv(-initial_diag_real), "diag_param_real", learnable["A"])
        self.register(initial_diag_imag, "diag_param_imag", learnable["A"])
        self.register(initial_BC, "BC_param", learnable["B"] or learnable["C"])
        self.register(initial_dt_param, "dt_param", learnable["dt"])
        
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

    def get_params(self):

        diag = -self.positiviser(self.diag_param_real) + 1j * self.diag_param_imag # (N)
        BC = self.BC_param # (N, D)
        dt = self.positiviser(self.dt_param) # ()

        return diag, BC, dt
    
    def get_descretized(self):
        diag, BC, dt = self.get_params()
        dLambda = dt * diag
        dA = torch.exp(dLambda)
        dBC = torch.exp(-dLambda) * torch.expm1(dLambda) * BC
        return

    def forward(self, length: int):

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

class S4Layer(torch.nn.Module):
    def __init__(
            self,
            d_model: int,
            d_state: int,
            seq_first: bool,
            ignore_D: bool = False,
            drop_kernel: float = 0.0,
            **addtional_kernel_args,
            ):
        
        # No Activation
        
        super().__init__()
        self.d_model = d_model
        self.seq_first = seq_first 
        self.d_state = d_state
        self.ingnore_D = ignore_D

        initial_B = torch

        self.kernel = S4Kernel(
            d_model= self.d_model,
            d_state= self.d_state,
            **addtional_kernel_args
        )

        self.drop_kernel = torch.nn.Dropout(drop_kernel) if drop_kernel > 0.0 else torch.nn.Identity()

    def get_params(self):
        pass

    def compute_kernel(self, L: int, device:torch.device):
        Lambda, B, C, dt = self.get_params()
        lt = torch.exp(torch.einsum("n, l, ln",-Lambda, t))
        Kt = torch.einsum("ln, nd, en -> lde", lt, B, C)
        



    def forward(self, u: torch.Tensor):
        """
        x: (B D L) if not seq_first else (B L D)
        """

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
    

