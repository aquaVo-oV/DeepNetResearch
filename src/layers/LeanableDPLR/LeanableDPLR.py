from pickle import TRUE
import torch
import math
import numpy as np
import torch.nn.functional as F

from .Cauchymult import cauchy_keops as cauchy_mult

@torch.no_grad
def init_dt(
        d_model: int,
        d_state: int,
        dt_range: tuple,
        inv_transform
    ):
    shape = (d_model, d_state)
    # Initialize log dt
    inv_dt = torch.rand(*shape) * (
        math.log(dt_range[1]) - math.log(dt_range[0])
    ) + math.log(dt_range[0])

    # inv_dt = 0.01 * torch.ones(*shape)

    if inv_transform is not None:
        inv_dt = inv_transform(torch.exp(inv_dt))

    return inv_dt

class S4Kernel(torch.nn.Module):

    def __init__(
            self,
            # need
            d_model: int,
            d_state: int,
            # delta optional
            dt_range: tuple = (0.001, 0.01),
            dt_tie: bool = True,
            # transform optional
            dt_learn: bool = True,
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
        self.learn_dt = dt_learn
        
        # self.positivizer = F.softplus
        # self.positivizer_inv = lambda x : torch.log(torch.exp(x)-1)
        self.positivizer = torch.exp
        self.positivizer_inv = torch.log
        
        eig_core = ((2 * torch.arange(0, d_state // 2) + 1)*1j).reciprocal().view(1, -1)
        # eig_core = ((2 * torch.arange(0, d_state // 2) + 1)*1j).reciprocal()

        dt_param = init_dt(
            self.d_model,
            self.d_state // 2 if not dt_tie else 1,
            self.dt_range,
            self.positivizer_inv
        )
        
        C = torch.view_as_real(
            torch.randn(
            self.d_model,
            (self.d_state + 1)// 2,
            dtype=self.cdtype)
        )

        norm_param = torch.log(2 * torch.ones(self.d_model, 1))
        # norm_param = torch.zeros(self.d_model, 1)
        reduction_param = torch.zeros(self.d_model, 1)
        
        # typing
        self.eig_core: torch.Tensor
        self.C: torch.Tensor
        self.dt_param: torch.Tensor
        self.norm_param: torch.Tensor
        self.reduction_param: torch.Tensor

        self.register(eig_core, "eig_core", False)
        # register
        self.register(dt_param, "dt_param", self.learn_dt)
        self.register(C, "C", True)
        self.register(norm_param, "norm_param", True)
        self.register(reduction_param, "reduction_param", True)
        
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
        
        norm_value = self.positivizer(self.norm_param)
        reduction_value = -self.positivizer(self.reduction_param)
        
        diag_im = self.eig_core * norm_value * norm_value
        diag_real = reduction_value
        diag = diag_real + diag_im
        
        P = (math.sqrt(2) * norm_value) * self.eig_core # (d, N)
        B = -2 * self.eig_core * norm_value # (d, N)
        
        C = torch.view_as_complex(self.C)
        dt = self.positivizer(self.dt_param)
        Q = P.conj()

        return dt, diag, P, Q, B, C
    
    def get_omega(self, L: int):

        # Use cached if available
        if hasattr(self, 'omega') and self.omega.size(-1) == L//2+1:
            return self.omega, self.z

        dtype = self.cdtype
        device = self.dt_param.device

        omega = torch.tensor(np.exp(-2j * np.pi / (L)), dtype=dtype, device=device) # \omega_{2L}
        omega = omega ** torch.arange(0, L // 2 + 1, device=device)
        z = 2 * (1 - omega) / (1 + omega)

        # Cache
        if True:
            self.omega = omega
            self.z = z
        
        return omega, z

    def forward(self, length: int):

        # パラメータの取得
        dt, diag, P, Q, B, C = self.get_params()
        omega, z = self.get_omega(length)
        A = diag * dt  # (H N)
        B = torch.stack([B, P], dim=-3) # (2, H, N)
        C = torch.stack([C, Q], dim=-3) # (2, H, N)

        # kernelを計算
        v = B.unsqueeze(-3) * C.unsqueeze(-4)  # (2, 2, H, N)
        v = v * dt  # Incorporate dt into B
        r = cauchy_mult(v, z, A) # (2, 2, H, L)
        k_f = r[0, 0, :, :] - r[0, 1, :, :] * r[1, 0, :, :] / (1 + r[1, 1, :, :]) # (H, L)        
        k_f = k_f * 2 / (1 + omega) # (H, L)

        # kernelを計算
        k = torch.fft.irfft(k_f, n=length)  # (H, L)
        k = k[..., :length] # (H, L)
        return k

class LearnableDPLR(torch.nn.Module):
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

        if not ignore_D :
            self.D = torch.nn.Parameter(torch.randn(self.d_model))

        self.kernel = S4Kernel(
            d_model= self.d_model,
            d_state= self.d_state,
            **addtional_kernel_args
        )

        self.drop_kernel = torch.nn.Dropout(drop_kernel) if drop_kernel > 0.0 else torch.nn.Identity()

    def forward(self, x: torch.Tensor):
        """
        x: (B D L) if not seq_first else (B L D)
        """

        # Always work with (B D L) dimension in this module
        if self.seq_first: x = x.transpose(-1, -2)

        L = x.size(-1)
        k = self.kernel(length=L) # (H L)
        # Kernel dropout
        k = self.drop_kernel(k)

        # In principle, we could pad to l_kernel+L-1 instead of l_kernel+L, but we choose the latter for
        # equational simplicity. Additionally, we have not experimented to compare the efficiency of the two.
        k_f = torch.fft.rfft(k, n= 2*L) # (H L)
        x_f = torch.fft.rfft(x, n= 2*L) # (B H L)
        y_f = torch.einsum('bhl,hl->bhl', x_f, k_f)
        y: torch.Tensor = torch.fft.irfft(y_f, n= 2*L)[..., :L] # (B H L)

        d = 0. if self.ingnore_D else torch.einsum('bhl,h->bhl', x, self.D) 
        # Compute D term in state space equation - essentially a skip connection
        y = y + d
        
        if self.seq_first: y = y.transpose(-1, -2)
        
        return y

