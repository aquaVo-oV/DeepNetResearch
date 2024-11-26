
import torch

_conj = lambda x: torch.cat([x, x.conj()], dim=-1)
def cauchy_native(v: torch.Tensor, z: torch.Tensor, w: torch.Tensor):
    """
    v: (..., N)
    z: (..., L)
    w: (..., N)
    returns: (..., L) \sum v/(z-w)
    """
    v = _conj(v)
    w = _conj(w)
    cauchy_matrix = v.unsqueeze(-1) / (z.unsqueeze(-2) - w.unsqueeze(-1)) # (... N L)
    return torch.sum(cauchy_matrix, dim=-2)


try :
    import pykeops
    import pykeops.torch
    def _broadcast_dims(*tensors: torch.Tensor):
        max_dim = max([len(tensor.shape) for tensor in tensors])
        tensors = [tensor.view((1,)*(max_dim-len(tensor.shape))+tensor.shape) for tensor in tensors]
        return tensors

    def cauchy_keops(v: torch.Tensor, z: torch.Tensor, w: torch.Tensor):
        expr_num = 'z * ComplexReal(v) - Real2Complex(Sum(v * w))'
        expr_denom = 'ComplexMult(z-w, z-Conj(w))'

        cauchy_mult = pykeops.torch.Genred(
            f'ComplexDivide({expr_num}, {expr_denom})',
            [
                'v = Vj(2)',
                'z = Vi(2)',
                'w = Vj(2)',
            ],
            reduction_op='Sum',
            axis=1,
        )

        v, z, w = _broadcast_dims(v, z, w)
        v = torch.view_as_real(v)
        z = torch.view_as_real(z)
        w = torch.view_as_real(w)

        r = 2*cauchy_mult(v, z, w, backend='GPU')
        return torch.view_as_complex(r)
except :
    print("Warning: pykeops was'nt loaded.")
    cauchy_keops = cauchy_native
    
print("Warning: forcibly cauchy_native is used.")
cauchy_keops = cauchy_native
    