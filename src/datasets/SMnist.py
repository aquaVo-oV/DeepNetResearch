import torch
import torch.utils
import torch.utils.data
import torchvision

class SMnistDataset(torchvision.datasets.MNIST):
    def __init__(self, train: bool) -> None:
        
        def unsqueeze(tensor: torch.Tensor):
            return tensor.unsqueeze(-1)
        
        super().__init__(
            root= "resource",
            train= train,
            transform= torchvision.transforms.Compose([
                torchvision.transforms.ToTensor(),
                torch.nn.Flatten(0),
                unsqueeze
                ]),
            download= True
        )

def test():
    mnist = SMnistDataset()
    loader = torch.utils.data.DataLoader(mnist)
    print(loader)
