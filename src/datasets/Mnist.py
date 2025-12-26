import torch
import torch.utils
import torch.utils.data
import torchvision

class MnistDataset(torchvision.datasets.MNIST):
    def __init__(self, train: bool) -> None:
        
        def unsqueeze(tensor: torch.Tensor):
            return tensor.unsqueeze(-1)
        
        super().__init__(
            root= "resource",
            train= train,
            transform= torchvision.transforms.Compose([
                torchvision.transforms.ToTensor(),
                torch.nn.Flatten(0, 1),
                unsqueeze
                ]),
            download= True
        )

def test():
    mnist = MnistDataset()
    loader = torch.utils.data.DataLoader(mnist)
    print(loader)
