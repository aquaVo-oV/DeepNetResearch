import torch
import types

registory = types.MappingProxyType({
    "sgd": torch.optim.SGD,
    "adam": torch.optim.Adam,
})