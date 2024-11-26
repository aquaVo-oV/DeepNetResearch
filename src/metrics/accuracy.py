
from pathlib import Path
import torch
import torch.utils
import torch.utils.data

@torch.no_grad
def accuracy_metric(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device
    ):
    
    correct = 0
    allcount = 0
    for src, tgt in loader:
        src = src.to(device)
        tgt = tgt.to(device)
        output = model(src, tgt)
        pred: torch.Tensor = torch.argmax(output[1], axis= -1)
        correct += torch.sum(tgt == pred).item()
        allcount += pred.shape[0]
    
    accuracy = correct / allcount
    
    return f"accuracy {accuracy}", accuracy 
        
    
    