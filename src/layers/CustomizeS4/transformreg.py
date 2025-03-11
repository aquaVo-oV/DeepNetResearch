import types
import torch

import torch.nn.functional as F

bias = 1e-4

transform_reg = types.MappingProxyType({
    None: lambda x : x,
    "none": lambda x : x,
    "identity": lambda x : x,
    "exp": torch.exp,
    "nexp": lambda x: -torch.exp(x),
    "b_relu": lambda x : x,
    "sigmoid": torch.sigmoid,
    "softplus": F.softplus
})

inv_transform_reg = types.MappingProxyType({
    None: lambda x : x,
    "none": lambda x : x,
    "identity": lambda x : x,
    "exp": torch.log, 
    "nexp": lambda x: torch.log(-x), 
    "b_relu": lambda x : F.relu(x) + bias,
    "sigmoid": torch.logit,
    "softplus": lambda x: torch.log(torch.exp(x)-1)
})
