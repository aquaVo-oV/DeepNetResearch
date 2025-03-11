from sympy import im
import pathlib, yaml
import torch, math

from .SimpleTrainier import SimpleTrainer
from ..layers.ReadingYaml.ModelFromYaml import ModelFromYaml
from ..optimizers import registory as optim_registory
from ..schedulers import registory as scheduler_registory
from ..datasets import registory as dataset_registory
from ..metrics import registory as metric_registory
        
from src.utils import deep_connect, show_nested_dict

import torchinfo

class YamlTrainer(SimpleTrainer):
    def __init__(
            self,
            yaml_path: pathlib.Path,
            overwrite_dict: dict = {},
            ) -> None:
        
        #TODO こいつらをクラス外へ
        with yaml_path.open(mode="r") as f:
            configs: dict = yaml.safe_load(f)
        args = deep_connect(configs, overwrite_dict)

        assert set(args) == {
            "model",
            "optim",
            "scheduler",
            "dataset",
            "metrics",
            "epochs",
            "batchsize"
            }
        
      
        assert "_interval_" in args["scheduler"]

        model_args: dict = args["model"]
        optim_args: dict = args["optim"]
        scheduler_args: dict = args["scheduler"]
        dataset_args: dict = args["dataset"]

        metrics = [metric_registory[mt] for mt in args["metrics"]]       
        epochs = args["epochs"]
        batchsize = args["batchsize"]

        optim_name = optim_args.pop("_name_")
        scheduler_name = scheduler_args.pop("_name_")
        dataset_name = dataset_args.pop("_name_")
        
        out_name = model_args.pop("_out_")
        scheduler_interval = scheduler_args.pop("_interval_")
        
        model: torch.nn.Module = ModelFromYaml(model_args, out_name)

        optimizer = optim_registory[optim_name](
            params= model.parameters(),
            **optim_args
            )

        scheduler = scheduler_registory[scheduler_name](
            optimizer=optimizer,
            **scheduler_args
        )

        train_dataset = dataset_registory[dataset_name](
            train = True
        )
        eval_dataset = dataset_registory[dataset_name](
            train = False
        )

        torchinfo.summary(model= model)

        super().__init__(
            model= model,
            optimizer= optimizer,
            scheduler= scheduler,
            train_dataset= train_dataset,
            eval_dataset= eval_dataset,
            scheduler_interval= scheduler_interval,
            epochs= epochs,
            batch_size= batchsize,
            metrics= metrics
            )
        
        
