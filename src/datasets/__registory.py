import types
from .SMnist import SMnistDataset
from torchvision.datasets.mnist import MNIST
from .LRA.Pathfinder import PathfinderDataset
from .LRA.AAN import AANDataset

registory = types.MappingProxyType({
    "aan": AANDataset,
    "pathfinder": PathfinderDataset,
    "smnist": SMnistDataset,
    "mnist": MNIST
})