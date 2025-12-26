
import torch
import typing 

def parallel_scan(
    x: torch.Tensor,
    op: typing.Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    identity: torch.Tensor,
    dim: int = -1,
    exclusive: bool = False,
) -> torch.Tensor:
    """
    Hillis–Steele の O(L log L) 並列スキャン.
    x: [..., L, ...]
    op: 結合的な2項演算 (例: torch.add, torch.maximum など)
    identity: op の単位元（x と同shapeにブロードキャスト可能）
    dim: スキャン軸
    exclusive: True なら排他的スキャン（i未満の畳み込み）
    """
    if dim < 0:
        dim += x.ndim
    
    # スキャン軸を末尾にする
    perm = list(range(x.ndim))
    perm[dim], perm[-1] = perm[-1], perm[dim]
    inv_perm = [0]*x.ndim
    for i,p in enumerate(perm): inv_perm[p]=i
    y = x.permute(*perm).clone()  # [..., L]
    
    #こっからメイン
    L = y.shape[-1]
    offset = 1
    while offset < L:
        # y[..., offset:] = op(y[..., offset:], y[..., :-offset])
        left  = y[..., offset:].clone()   # 古い値を保持
        right = y[..., :-offset]
        y[..., offset:] = op(left, right)
        offset <<= 1

    if exclusive:
        # 右に1つシフトして単位元を先頭に入れる
        y = torch.cat([identity.expand_as(y[..., :1]), y[..., :-1]], dim=-1)

    return y.permute(*inv_perm)