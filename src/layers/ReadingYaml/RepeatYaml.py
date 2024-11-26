
import typing
import torch
from .ModelFromYaml import ModelFromYaml


class RepeatYaml(torch.nn.Module):
    def __init__(
            self,
            count: int,
            layers: dict,
            out: typing.Union[list[str], str]
        ):
        
        super().__init__()
        assert isinstance(count, int)
        
        self.submodels = torch.nn.ModuleList([
            ModelFromYaml(layer_args=layers, out_names= out)
            for _ in range(count)    
        ])
    
    def forward(self, *args):
        # 後半は引数をinputに、前半はoutputをinputに。
        x = args
        for ly in self.submodels: x = ly(*(x + args[len(x):]))
        # if isinstance(x, tuple) and len(x) == 1:
        #     return x[0]
        # else :
        
        return x
        
