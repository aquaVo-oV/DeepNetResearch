import types
from .SMnist import SMnistDataset
from torchvision.datasets.mnist import MNIST
from .DarcyDataset import DarcyDataset
from .Mnist import MnistDataset

registory = types.MappingProxyType({
    "smnist": SMnistDataset,
    "mnist": MnistDataset,
    "darcy": DarcyDataset
})