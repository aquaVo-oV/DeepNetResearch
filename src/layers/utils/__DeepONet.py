import torch


class MLP(torch.nn.Module):
    def __init__(
        self,
        *layerdims: int,
        acts: type[torch.nn.Module] = torch.nn.GELU,
        outact: bool = False,
        outbias: bool = True
        ) -> None:
        
        super().__init__()
        final_act_num = len(layerdims) - 1 if outact else len(layerdims) - 2
        final_bias_num = len(layerdims) - 1 if outbias else len(layerdims) - 2
        
        self.layers = torch.nn.ModuleList([
            torch.nn.Linear(
                layerdims[i],
                layerdims[i + 1],
                bias = i < final_bias_num
                )
            for i in range(len(layerdims) - 1)
        ])
        self.acts = torch.nn.ModuleList([
            acts() if i < final_act_num else torch.nn.Identity()
            for i in range(len(layerdims) - 1)
        ])
        
    def forward(self, x: torch.Tensor):
        for layer, act in zip(self.layers, self.acts):
            x = layer(x)
            x = act(x)
        return x


class StackedDeepOnet(torch.nn.Module):
    def __init__(
        self,
        trunk_in: int,
        branch_num: int,
        branch_dim: int,
        inner_dim: int,
        branch_act: type[torch.nn.Module] = torch.nn.GELU,
        trunk_act: type[torch.nn.Module] = torch.nn.GELU,
        ):
        super().__init__()
        
        self.trunk_in = trunk_in
        self.branch_num = branch_num
        self.branch_dim = branch_dim
        self.inner_dim = inner_dim
        
        self.branch_act = branch_act()
        self.trunk_act = trunk_act()
        
        w = 2*torch.rand(inner_dim, trunk_in) - 1.
        zeta = 2*torch.rand(inner_dim) - 1.
        xi = 2*torch.rand(inner_dim, branch_dim, branch_num) - 1.
        theta = 2*torch.rand(inner_dim, branch_dim) - 1.
        c = 2*torch.rand(inner_dim, branch_dim) - 1.
        
        self.w = torch.nn.Parameter(w)
        self.zeta = torch.nn.Parameter(zeta)
        self.xi = torch.nn.Parameter(xi)
        self.theta = torch.nn.Parameter(theta)
        self.c = torch.nn.Parameter(c)
        
    def forward(self, branch: torch.Tensor, trunk: torch.Tensor):
        # branch: (..., branch_num)
        # trunk: (..., trunk_num, trunk_in)
        # out: (..., trunk_num)
        
        return torch.einsum(
            "ki, ...ki, ...mk -> ...m",
            self.c,
            self.branch_act(torch.einsum("kij, ... j -> ...ki", self.xi, branch) + self.theta), # (..., inner_dim, branch_dim)
            self.trunk_act(torch.einsum("kj, ...j -> ...k", self.w, trunk) + self.zeta) # (..., trunk_num, inner_dim)
        )
        
class UnstackedDeepOnet(torch.nn.Module):
    def __init__(
        self,
        trunk_in: int,
        branch_num: int,
        branch_dim: int,
        inner_dim: int,
        branch_act: type[torch.nn.Module] = torch.nn.GELU,
        trunk_act: type[torch.nn.Module]  = torch.nn.GELU,
        ):
        super().__init__()
        
        self.trunk_in = trunk_in
        self.branch_num = branch_num
        self.branch_dim = branch_dim
        self.inner_dim = inner_dim
        
        self.branch_act = branch_act
        self.trunk_act = trunk_act
        
        self.branch_nw = MLP(branch_num, branch_dim, inner_dim, acts= branch_act, outbias= False)
        self.trunk_nw = MLP(trunk_in, inner_dim, acts= trunk_act, outact= True)
        
        
    def forward(self, branch: torch.Tensor, trunk: torch.Tensor):
        # branch: (..., branch_num)
        # trunk: (..., trunk_num, trunk_in)
        # out: (..., trunk_num)
        
        return torch.einsum(
            "... i, ...ji -> ...j",
            self.branch_nw(branch),
            self.trunk_nw(trunk)
            )
        