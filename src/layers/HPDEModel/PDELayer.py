import torch, einops
import collections, math
import numpy as np

from .GHiPPO import getNPLR, getEFMatrix
from .transformreg import transform_reg, inv_transform_reg
from .Cauchymult import cauchy_keops as cauchy_mult

def power(A: torch.Tensor, L: int):
    """Compute A^L

    A: (..., N, N)
    """

    I = torch.eye(A.shape[-1]).to(A)

    powers = A
    while True:
        if L % 2 == 1: I = powers @ I
        L //= 2
        if L == 0: break
        powers = powers @ powers
        
    return I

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

@torch.no_grad
def correct_init_C(
        dx: int,
        L: int,
        dt: torch.Tensor,
        k: float,
        a,
        default_C: torch.Tensor,
    ):
    
    d_state = default_C.shape[-1]
    
    A, B = getEFMatrix(d_state, dx, k, a)
    assert all(torch.linalg.det(torch.eye(d_state) - 0.5 * dt.unsqueeze(-1) * A) > 1e-4)
    dA = torch.linalg.inv(torch.eye(d_state) - 0.5 * dt.unsqueeze(-1) * A) @ (torch.eye(d_state) + 0.5 * dt.unsqueeze(-1) *A)
    C = torch.einsum(
        "h n m, h n -> h m",
        (torch.eye(d_state) - power(dA, L))[..., :d_state// 2].to(default_C),
        default_C,
    )

    return C.clone()

class PDEKernel(torch.nn.Module):

    def __init__(
            self,
            # need
            d_model: int,
            d_state: int,
            initial_length: int,
            # delta optional
            dt_range: tuple = (0.001, 0.1),
            dt_tie: bool = True,
            dx: int = 1,
            k: float = -1,
            kai: int = 2,
            # transform optional
            learnable: dict = {},
            dt_transform: dict = None,
            diag_real_transform: dict = "nexp",
            diag_imag_transform: dict = None,
            ):
        # if dt_tie = True, dt_range = (dt, dt) and learnable = false this means dt fixed by dt
        
        super().__init__()
        
        def a(x):
            return kai * x**(kai - 1) + 1

        self.dtype = torch.float
        self.cdtype = torch.cfloat
        
        self.d_model = d_model
        self.d_state = d_state
        self.dt_range = dt_range
        self.dt_tie = dt_tie 
        self.dx = dx
        self.learnable = learnable
        
        self.a = a
        self.k = k

        self.dt_transform = transform_reg[dt_transform]
        self.diag_real_transform = transform_reg[diag_real_transform]
        self.diag_imag_transform = transform_reg[diag_imag_transform]

        self.dt_inv_transform = inv_transform_reg[dt_transform]
        self.diag_real_inv_transform = inv_transform_reg[diag_real_transform]
        self.diag_imag_inv_transform = inv_transform_reg[diag_imag_transform]

        # learnableが設定されてないなら、パラメータは学習する
        learnable_default = collections.defaultdict(lambda : True)
        learnable_default.update(learnable)
        learnable = learnable_default

        # get initial tensor
        diag, P, B = getNPLR(self.d_state, self.dx, k, a)
        diag = einops.repeat(diag, "n -> d n", d = d_model)
        P = einops.repeat(P, "n -> d n", d = d_model)
        B = einops.repeat(B, "n -> d n", d = d_model)
        
        inv_dt = init_dt(
            self.d_model,
            self.d_state // 2 if not dt_tie else 1,
            self.dt_range,
            self.dt_inv_transform
        )
        
        C = correct_init_C(
            L = initial_length,
            dx = self.dx,
            dt = self.dt_transform(inv_dt),
            k = k,
            a = a,
            default_C = torch.randn(
                self.d_model,
                self.d_state,
                dtype=self.cdtype
            )
        )

        inv_diag_real = self.diag_real_inv_transform(diag.real)
        inv_diag_imag = self.diag_imag_inv_transform(diag.imag)

        # typing
        self.inv_diag_real: torch.Tensor
        self.inv_diag_imag: torch.Tensor
        self.P: torch.Tensor
        self.B: torch.Tensor
        self.C: torch.Tensor
        self.inv_dt: torch.Tensor

        # register
        self.register(inv_diag_real, "inv_diag_real", learnable["A"])
        self.register(inv_diag_imag, "inv_diag_imag", learnable["A"])
        self.register(torch.view_as_real(P), "P", learnable["A"])
        self.register(torch.view_as_real(B), "B", learnable["B"])
        self.register(torch.view_as_real(C), "C", learnable["C"])
        self.register(inv_dt, "inv_dt", learnable["dt"])
        
        # l_kernel
        # self.l_kernel: torch.Tensor
        # self.register_buffer('l_kernel', torch.tensor(0))

    def register(
            self,
            tensor: torch.Tensor,
            name: str,
            learnable: bool
            ):
        if learnable:
            self.register_buffer(name, tensor.clone())
        else:
            self.register_parameter(name, torch.nn.Parameter(tensor.clone()))

    def get_params(self):
        diag = (
            self.diag_real_transform(self.inv_diag_real) 
            + 1j * self.diag_imag_transform(self.inv_diag_imag)
        )
        P = torch.view_as_complex(self.P)
        B = torch.view_as_complex(self.B)
        C = torch.view_as_complex(self.C)
        dt = self.dt_transform(self.inv_dt)
        Q = P.conj()

        return dt, diag, P, Q, B, C
    
    def get_omega(self, L: int):

        # Use cached if available
        if hasattr(self, 'omega') and self.omega.size(-1) == L//2+1:
            return self.omega, self.z

        dtype = self.cdtype
        device = self.inv_diag_imag.device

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

class PDELayer(torch.nn.Module):
    def __init__(
            self,
            d_model: int,
            d_state: int,
            seq_first: bool,
            ignore_D: bool = False,
            drop_out: float = 0.0,
            drop_kernel: float = 0.0,
            **addtional_kernel_args,
            ):
        
        super().__init__()
        self.d_model = d_model
        self.seq_first = seq_first 
        self.d_state = d_state
        self.ingnore_D = ignore_D

        if not ignore_D :
            self.D = torch.nn.Parameter(torch.randn(self.d_model))

        self.kernel = PDEKernel(
            d_model= self.d_model,
            d_state= self.d_state,
            **addtional_kernel_args
        )

        self.drop = torch.nn.Dropout(drop_out) if drop_out > 0.0 else torch.nn.Identity()
        self.drop_kernel = torch.nn.Dropout(drop_kernel) if drop_kernel > 0.0 else torch.nn.Identity()

        self.activation = torch.nn.GELU()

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
        y = self.drop(y)

        if self.seq_first: y = y.transpose(-1, -2)
        y = self.activation(y)

        return y

