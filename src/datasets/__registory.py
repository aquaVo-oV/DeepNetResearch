import types
from .SMnist import SMnistDataset
from torchvision.datasets.mnist import MNIST
from .DarcyDataset import DarcyDataset

registory = types.MappingProxyType({
    "smnist": SMnistDataset,
    "mnist": MNIST,
    "darcy": DarcyDataset
})