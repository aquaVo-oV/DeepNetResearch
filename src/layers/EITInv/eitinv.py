
import functools
import torch
import typing

class EITInvOP(torch.nn.Module):
    def __init__(
        self,
        gamma_net: torch.nn.Module,
        u_net: torch.nn.Module,
        sampler: typing.Callable,
        weight: tuple[int, int, int] = (1, 1, 1)
        ) -> None:
        super().__init__()
        
        # gamma_net : (N, 2) -> (N, 1)
        # u_net : (N, 2) -> (N, 1)
        
        self.gamma_net = gamma_net
        self.u_net = u_net
        self.sampler = sampler
        self.weight = weight
        
    def forward(
        self,
        f_on_bd: torch.Tensor,
        u_on_bd: torch.Tensor,
        boundary: torch.Tensor,
        ):
        # f_on_bd: (B, N)
        # u_on_bd: (B, N)
        # boundary: (B, N, 2) or (N, 2)
        
        
        inn_loss = self.__get_inner_loss(f_on_bd= f_on_bd)
        bdloss, obsloss = self.__get_bd_loss(
            f_on_bd= f_on_bd,
            u_on_bd= u_on_bd,
            boundary= boundary
        )
        
        
        return self.weight[0] * inn_loss + self.weight[1] * bdloss + self.weight[2] * obsloss
    
    def __get_inner_loss(
        self,
        f_on_bd: torch.Tensor
        ):
        # f_on_bd: (B, N) = (1, N)
    
        s: torch.Tensor = self.sampler(device= f_on_bd.device) # (?, 2)
        
        # for getting differential, we need sx and sy to reconstruct s
        sx = s[..., 0].broadcast_to(f_on_bd.shape[0], s.shape[0]) # (B, ?)
        sx.requires_grad = True
        sy = s[..., 1].broadcast_to(f_on_bd.shape[0], s.shape[0]) # (B, ?)
        sy.requires_grad = True
        s = torch.stack([sx, sy], dim= -1) # (B, ?, 2)
        
        u_apx: torch.Tensor = self.u_net(f_on_bd, s) # (B, ?)
        
        gamma: torch.Tensor = self.gamma_net(s) # (B, ?, 1)
        
        gradu = torch.stack(
            torch.autograd.grad(
                u_apx,
                (sx, sy),
                grad_outputs= torch.ones_like(u_apx),
                retain_graph=True,
                create_graph=True,
                allow_unused=False
            ),
            dim= -1
        ) # (B, ?, 2)
    
        gamma_gradu = gamma * gradu # (B, ?, 2)
        divx = torch.autograd.grad(
            gamma_gradu[..., 0],
            sx,
            grad_outputs= torch.ones_like(gamma_gradu[..., 0]),
            retain_graph=True,
            create_graph=True,
            allow_unused=True
        )[0] # (B, ?)
        divy = torch.autograd.grad(
            gamma_gradu[..., 1],
            sy,
            grad_outputs= torch.ones_like(gamma_gradu[..., 1]),
            retain_graph=True,
            create_graph=True,
            allow_unused=True
        )[0] # (B, ?)
        L_gamma = (divx + divy) ** 2 # (B, ?)
        inn_loss = torch.mean(L_gamma)
        
        coff = False
        if coff :
            params = list(self.u_net.parameters())  # モデルのパラメータリスト listってしないと型でバグる
            # パラメータに対する勾配を計算
            # 各サンプルに対してパラメータごとの勾配を計算 
            grL = [
                [
                    torch.autograd.grad(
                        L_sample, 
                        params,
                        retain_graph= True
                    )   
                    for L_sample in L_sample_b
                ]
                for L_sample_b in L_gamma
            ] # B x N x P x (???)
            
            # catを用いて、各バッチごとに各パラメータを直列に結合
            serial_gr = [
                torch.stack([
                    torch.cat([
                        t.view(-1)
                        for t in sample_gr
                    ])
                    for sample_gr in grL_sample
                ], dim=-1)
                for grL_sample in grL
            ] # B x (N, allparameter)
            
            
        
        return inn_loss

    
    def __get_bd_loss(
        self,
        f_on_bd: torch.Tensor,
        u_on_bd: torch.Tensor,
        boundary: torch.Tensor,
        ):
        # f_on_bd: (B, N) = (1, N)
        # u_on_bd: (B, N) = (1, N)
        # boundary: (B, N, 2) or (N, 2)
        
        bdx = boundary[..., 0].broadcast_to(f_on_bd.shape)
        bdx.requires_grad = True
        bdy = boundary[..., 1].broadcast_to(f_on_bd.shape)
        bdy.requires_grad = True
        boundary = torch.stack([bdx, bdy], dim= -1) # (B, N, 2)
        
        # if bd is tied with f and u
        u_apx: torch.Tensor = self.u_net(f_on_bd, boundary) # (B, N)
        gamma: torch.Tensor = self.gamma_net(boundary) # (B, N, 1)
        
        gradu = torch.stack(
            torch.autograd.grad(
                u_apx,
                (bdx, bdy),
                grad_outputs= torch.ones_like(u_apx),
                retain_graph=True,
                create_graph=True,
            ),
            dim= -1
        ) # (B, N, 2)
    
        rdu = torch.einsum("...j, ...j-> ...", boundary, gradu * gamma) # (B, N)
        
        bdloss = torch.nn.functional.mse_loss(rdu, f_on_bd, reduction= "mean")
        obsloss = torch.nn.functional.mse_loss(u_apx, u_on_bd, reduction= "mean")
        
        coff = False
        if coff :
            bd_serial = bdloss.unbind(dim=0) # ()
           
        
        return bdloss, obsloss

from ..utils import MLP, UnstackedDeepOnet
from .sampler import sample_from_circle_uniform

class EITInvOPUnit(EITInvOP):
    def __init__(
        self,
        branch_sample_point: int,
        gamma_mid_dim: int = 128,
        u_bmid_dim: int = 128,
        ip_dim: int = 128, # inner product dim
        samplesize: int = 200,
        weight: tuple[int, int, int] = (1, 1, 1)
        ) -> None:
        
        super().__init__(
            gamma_net = MLP(
                2, gamma_mid_dim, 1
            ),
            u_net = UnstackedDeepOnet(
                trunk_in= 2,
                branch_num= branch_sample_point,
                branch_dim= u_bmid_dim,
                inner_dim= ip_dim
            ),
            sampler= functools.partial(sample_from_circle_uniform, samplesize= samplesize),
            weight = weight
            )
        
def test():
    
    module = EITInvOPUnit(
        branch_sample_point= 40
    )
    f_dummy = torch.rand(20, 40)
    u_dummy = torch.rand(20, 40)
    theta = (2*torch.pi / 40)* torch.arange(40)
    x = torch.cos(theta)
    y = torch.sin(theta)
    bound = torch.stack([x, y], dim= -1)
    
    out = module(
        f_dummy,
        u_dummy,
        bound
    )
    
    print(out)

        
    """
    # ここに、u_serialをパラメータparamで偏微分したものを自動微分で求めたい
    u_serial = u_apx.unbind(dim=0) # タプルのリスト [(?,), (?,), ...] (B個)
    params = list(self.u_net.parameters())  # モデルのパラメータリスト
    """
    
    """
    # パラメータに対する勾配を計算
    param_gradients = []
    for i, u_sample in enumerate(u_serial):
        # 各サンプルに対してパラメータごとの勾配を計算
        sample_grads = torch.autograd.grad(
            u_sample.sum(),  # スカラー値が必要なため合計を取る
            params,
            retain_graph=True,
            create_graph=True,
            # allow_unused=True
        )
        param_gradients.append(sample_grads)
    
    # param_gradientsはリストのリスト：
    # [[param1_grad_batch1, param2_grad_batch1, ...], [param1_grad_batch2, param2_grad_batch2, ...], ...]
    """

    
if __name__ == "__main__":
    test()