import torch
import numpy as np
import math

def getEFMatrix(N: int, dx:float, k:float, a):
    # Give A, B GeneralizedHiPPOMatrix.
    
    dtype = torch.float
    i = np.arange(N, dtype=np.float64)
    col, row = np.meshgrid(i, i)
    r = a(i*dx)
    A_o = - dx * np.sqrt(r)[np.newaxis, :] * np.sqrt(r)[:, np.newaxis]
    dA = np.where(row >= col, A_o, 0)
    rd = -dx *(r - k) / 2
    dd = np.diag(dx*np.sqrt(r)*np.sqrt(r) + rd)
    E = dA + dd
    F = np.sqrt(r)
    F = F.copy()
    
    E = torch.as_tensor(E, dtype=dtype) # (N, N)
    F = torch.as_tensor(F, dtype=dtype) # (N)

    return E, F

def getNPLRProducer(N: int, dx: float, a):
    # Return low-rank matrix L such that A + L is normal
    i = torch.arange(N)
    P = torch.sqrt((dx / 2)* a(dx*i))
    return P

def getNPLR(
        d_state: int,
        dx: float,
        k:float,
        a
        ):
    # Constructs NPLR form of GHiPPO matrices.
    # Return:
    # diag: (N, N)
    # B: (N)
    # P: (N)

    cdtype = torch.cfloat
    diagonalize_precision= True

    E, F = getEFMatrix(d_state, dx, k, a) # (N, N), (N)
    P = getNPLRProducer(d_state, dx, a) # (N), (N)

    ApP = E + P.unsqueeze(-2)*P.unsqueeze(-1)
    
    _A = ApP + ApP.transpose(-1, -2)
    if (err := torch.sum((_A - _A[0,0]*torch.eye(d_state))**2) / d_state) > 1e-5: # if not torch.allclose(_A - _A[0,0]*torch.eye(N), torch.zeros(N, N), atol=1e-5):
        print("WARNING: HiPPO matrix not skew symmetric", err)

    I = torch.mean(torch.diagonal(ApP), -1) # (1)
    
    # Diagonalize in double precision
    if diagonalize_precision: ApP = ApP.to(torch.double)
    delta, U = torch.linalg.eigh((ApP - (I * torch.eye(d_state)))*-1j) # (N) (N, N)
    if diagonalize_precision: delta, U = delta.to(cdtype), U.to(cdtype)
    diag = I + 1j * delta

    # Only keep half of each conjugate pair
    _, idx = torch.sort(diag.imag)
    diag_sorted = diag[idx]
    U_sorted = U[:, idx]
    
    diag = diag_sorted[:d_state//2] 
    U = U_sorted[:, :d_state//2] 

    U_inv = U.conj().transpose(-1, -2)
    F = U_inv @ F.to(U) # U* B
    P = U_inv @ P.to(U) # U* P

    if False:
        B = B.real + 1j*torch.clamp(B.imag, min=-B_clip, max=B_clip)

    return diag, P, F
    

