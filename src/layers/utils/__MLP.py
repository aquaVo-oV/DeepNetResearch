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
