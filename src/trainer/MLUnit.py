from typing import Literal
import torch
import torch.utils
import torch.utils.data

class MLUnit():
    def __init__(
            self,
            model: torch.nn.Module,
            optimizer: torch.optim.Optimizer,
            scheduler: torch.optim.lr_scheduler.LRScheduler,
            train_dataset: torch.utils.data.Dataset,
            eval_dataset: torch.utils.data.Dataset,
            scheduler_interval: Literal["step", "batch"],
            epochs: int,
            batch_size: int,
            metrics: list
        ):
        
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.scheduler_interval = scheduler_interval
        self.epochs = epochs
        self.batch_size = batch_size
        self.metrics = metrics
        