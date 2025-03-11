
from pathlib import Path
import torch
import torch.utils
import torch.utils.data

import numpy as np

from src.layers.ReadingYaml.ModelFromYaml import ModelFromYaml
from src.layers.EITInv.eitinv import EITInvOPUnit

import matplotlib.pyplot as plt

fig = plt.figure()

def EITINV_metric(
    model: ModelFromYaml,
    loader: torch.utils.data.DataLoader,
    device: torch.device
    ):
    
     
    # bd = next(iter(loader))[2][0].to(device)
    x = y = torch.arange(-1, 1, 0.1)
    R = torch.stack(torch.meshgrid(x, y), dim=-1).to(device)
   
    model: EITInvOPUnit = model.layer_dict["main"]
    gamma = model.gamma_net(R)
    
    z = gamma[:,0].cpu().detach().numpy()
    x = R[...,0].cpu().detach().numpy()
    y = R[...,1].cpu().detach().numpy()

    # x = bd[:,0].cpu().detach().numpy()
    # y = bd[:,1].cpu().detach().numpy()
    
    fig.clear()
    ax = fig.add_subplot(projection='3d')

    ax.plot_surface(x, y, z, color='green')
    
    if False :
        x = y = np.arange(-1, 1, 0.1)
        X, Y = np.meshgrid(x, y)
        Z = np.exp(-5.0*(X**2 + Y**2)) + 1.0
        ax.plot_surface(X,Y,Z, cmap='terrain')
    
    plt.pause(.01)
    # print("gamma is" + str(gamma))
    
    return "",
        
    
    