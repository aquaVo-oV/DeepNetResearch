import torch
import math
from torch.optim.optimizer import Optimizer

class CosinewithWarmUpScheduler(torch.optim.lr_scheduler.LambdaLR):
    def __init__(
            self,
            optimizer: Optimizer,
            warmup_steps: int,
            training_steps: int
            ) -> None:

        def lambda_cosine_schedule_with_warmup(epoch: int):
            if epoch <= warmup_steps:
                return (epoch + 1) / warmup_steps
            else :
                return 1. + math.cos(math.pi * (epoch - warmup_steps) / (training_steps - warmup_steps)) 

        super().__init__(optimizer, lambda_cosine_schedule_with_warmup)