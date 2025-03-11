import torch
import types

from .lamb import Lamb

registory = types.MappingProxyType({
    "sgd": torch.optim.SGD,
    "adam": torch.optim.Adam,
    "lamb": Lamb
})