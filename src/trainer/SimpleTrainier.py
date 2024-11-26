import torch
import os
import time
import pathlib
import typing

import torch.utils
import torch.utils.data

import src.utils


class SimpleTrainer():
    def __init__(
            self,
            model: torch.nn.Module,
            optimizer: torch.optim.Optimizer,
            scheduler: torch.optim.lr_scheduler.LRScheduler,
            train_dataset: torch.utils.data.Dataset,
            eval_dataset: torch.utils.data.Dataset,
            scheduler_interval: typing.Literal["step", "epoch"],
            epochs: int = 20,
            batch_size: int = 1,
            metrics: typing.Callable = []
            ) -> None:
        
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler

        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset

        self.scheduler_interval = scheduler_interval
        self.epochs = epochs
        self.batch_size = batch_size
        
        self.metrics = metrics

    def train_step(
            self,
            *train_data: torch.Tensor
            ):
        
        self.optimizer.zero_grad()
        outputs : torch.Tensor = self.model(*train_data)
        loss = outputs[0].mean()

        loss.backward()
        self.optimizer.step()


        return loss.item() 

    def train_epoch(
            self,
            train_loader: torch.utils.data.DataLoader,
            logger: src.utils.LogManager,
            device: torch.device = None,
            log_interval = 100,
            ):
        
        # turn on train mode
        self.model.train()  
        total_loss = 0.
        start_time = time.time()

        for (batch, row_data) in enumerate(train_loader, start = 1):
            
            # data send to device
            if device is None:
                train_data = row_data
            else :
                train_data = (
                    datum.to(device) 
                    if isinstance(datum, torch.Tensor)
                    else datum
                    for datum in row_data
                    )

            # training model
            loss = self.train_step(*train_data)
            total_loss += loss
            
            if self.scheduler_interval == "step":
                self.scheduler.step()

            #log output
            if batch % log_interval == 0 :
                ms_per_batch = (time.time() - start_time) * 1000 / log_interval
                cur_loss = total_loss / batch # log_interval
                logger.print(
                    f"{batch:5d}/{len(train_loader)} batches",
                    f'{ms_per_batch:5.2f} ms/batch',
                    f'loss {cur_loss:5.10f}'
                )
                start_time = time.time()

        return total_loss / batch
        
    def evalute_step(
            self,
            *eval_data: torch.Tensor,
            ):

        outputs: torch.Tensor = self.model(*eval_data)
        loss = outputs[0].mean()

        return loss.item()

    def evalute_epoch(
            self,
            eval_loader: torch.utils.data.DataLoader,
            logger: src.utils.LogManager,
            device: torch.device,
            ):
        # turn on eval mode
        self.model.eval()

        # TODO validation loss is also metrics.
        total_loss = 0.
        for (batch, row_data) in enumerate(eval_loader, start= 1):
            # data send to device
            if device is None:
                eval_data = row_data
            else :
                eval_data = (datum.to(device) for datum in row_data)

            total_loss += self.evalute_step(*eval_data)
        avg_loss = total_loss / batch

        metric_value = [metric(self.model, eval_loader, device) for metric in self.metrics]
        metric_printee = (d[0] for d in metric_value if d is not None)

        #log output
        logger.print(
            f'val loss {avg_loss:5.4f}',
            *metric_printee
            )
        
        metric_out = sum((d[1:] for d in metric_value if d is not None and len(d) > 1), start=())

        return avg_loss, *metric_out
    
    def train(
            self,
            directory: pathlib.Path,
            out_name: str,
            device: torch.device = None,
            num_workers: int = 0,
            log_interval: int = 100,
            silent: bool = False,
            ):
    
        assert isinstance(directory, pathlib.Path)
        directory = directory / out_name
    
    
        logger = src.utils.LogManager(
            to_term= not silent,
            to_file= True,
            directory= directory,
            filename= "log.txt"
        )

        if device is not None:        
            self.model = self.model.to(device)

        if hasattr(self.train_dataset, "collate_fn"):
            collate_fn_train = self.train_dataset.collate_fn
        else : 
            collate_fn_train = None
            
        if hasattr(self.eval_dataset, "collate_fn"):
            collate_fn_eval = self.eval_dataset.collate_fn
        else : 
            collate_fn_eval = None


        train_loader = torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size = self.batch_size,
            shuffle = True,
            num_workers = num_workers,
            drop_last = True,
            pin_memory= True,
            collate_fn= collate_fn_train
            )

        eval_loader = torch.utils.data.DataLoader(
            self.eval_dataset,
            batch_size = self.batch_size,
            shuffle = False,
            num_workers = num_workers,
            drop_last = True,
            pin_memory= True,
            collate_fn= collate_fn_eval
            )

        model_param_dir = directory / "model_params"
        if not model_param_dir.exists():
            os.makedirs(model_param_dir, exist_ok= True)

        min_eval_loss = float("inf")
        train_losses = []
        eval_losses = []
        metrics_list = []
        for epoch in range(1, self.epochs + 1):

            logger.add_header(f"epoch {epoch:3d}")

            epoch_start_time = time.time()
            train_loss = self.train_epoch(
                train_loader= train_loader,
                logger= logger,
                device= device,
                log_interval= log_interval
            )

            logger.echo("-"*69)
            
            metrics = self.evalute_epoch(
                eval_loader= eval_loader,
                logger= logger,
                device= device,
            )

            epoch_end_time = time.time()
            dtime = epoch_end_time - epoch_start_time
            logger.print(f'elapsed {dtime} s')

            eval_loss = metrics[0]
            metrics = metrics[1:]
            
            if self.scheduler_interval == "epoch":
                self.scheduler.step()
            
            logger.echo("-"*69)
            logger.pop_header()

            # エポック初めにmetricsのリストの設定
            if epoch == 1:
                metrics_list = [[] for _ in metrics]

            train_losses.append(train_loss)
            eval_losses.append(eval_loss)
            
            for l, m in zip(metrics_list, metrics): l.append(m)

            if eval_loss < min_eval_loss:
                model_param_path = model_param_dir / f"./better_param{epoch}.mdl"
                torch.save(self.model.state_dict(), model_param_path)
                min_eval_loss = eval_loss
        
        # メトリクスの保存
        import numpy as np
        np.save(directory / "train_result.npy", np.array(train_losses))
        np.save(directory / "eval_result.npy", np.array(eval_losses))
        for i, m in enumerate(metrics_list): np.save(directory / f"metric{i}.npy", np.array(m))
        
        return train_losses, eval_losses, *metrics_list
    
        
