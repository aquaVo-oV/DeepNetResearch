from math import sqrt
from matplotlib.pylab import eigvals
import torch

def directDPLR(
        d_state: int,
        norm_value: float
        ):
    # Constructs NPLR form of GHiPPO matrices.
    # Return:
    # diag: (N)
    # B: (N)
    # P: (N)

    # メモ: 出力では共役な固有値分は出力しない
    cdtype = torch.cfloat
    
    eig_core = ((2 * torch.arange(0, d_state // 2) + 1)*1j).reciprocal()
    eig_val = eig_core * (norm_value **2)
    diag = eig_val - 1
    P = (sqrt(2) * norm_value) * eig_core
    B = -2 * eig_core * norm_value
    
    return diag, P, B