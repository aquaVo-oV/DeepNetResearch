import pathlib, yaml
import torch

from .MLUnit import MLUnit
from ..layers.ReadingYaml.ModelFromYaml import ModelFromYaml
from ..optimizers import registory as optim_registory
from ..schedulers import registory as scheduler_registory
from ..datasets import registory as dataset_registory
from ..metrics import registory as metric_registory
        
from ..utils import replace_values

def hparams_to_mlunit(hparams: dict):
    
    assert set(hparams) == {
        "model",
        "optim",
        "scheduler",
        "dataset",
        "metrics",
        "epochs",
        "batchsize"
        }
    
    assert "_interval_" in hparams["scheduler"]

    model_hparams: dict = hparams["model"]
    optim_hparams: dict = hparams["optim"]
    scheduler_hparams: dict = hparams["scheduler"]
    dataset_hparams: dict = hparams["dataset"]

    metrics = [metric_registory[mt] for mt in hparams["metrics"]]       
    epochs = hparams["epochs"]
    batchsize = hparams["batchsize"]

    optim_name = optim_hparams.pop("_name_")
    scheduler_name = scheduler_hparams.pop("_name_")
    dataset_name = dataset_hparams.pop("_name_")
    
    out_name = model_hparams.pop("_out_")
    scheduler_interval = scheduler_hparams.pop("_interval_")
    
    model: torch.nn.Module = ModelFromYaml(model_hparams, out_name)

    param_dicts = [
        { "params": [p] , "lr": getattr(p, "lr")}
        if hasattr(p, "lr") else 
        { "params": [p] }
        for p in model.parameters()
        ]

    optimizer = optim_registory[optim_name](
        params= param_dicts,
        **optim_hparams
        )

    scheduler = scheduler_registory[scheduler_name](
        optimizer=optimizer,
        **scheduler_hparams
    )

    train_dataset = dataset_registory[dataset_name](
        train = True
    )
    eval_dataset = dataset_registory[dataset_name](
        train = False
    )

    return MLUnit(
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

class MLUnitListFromYaml():
    def __init__(
            self,
            yaml_path: pathlib.Path,
            ) -> None:
        
        with yaml_path.open(mode="r") as f:
            hparams: dict = yaml.safe_load(f)
        iterate = hparams.pop("_iterate_", [{}])
        
        self.mlunit_list = [hparams_to_mlunit(replace_values(hparams, repd)) for repd in iterate]
        
    def __iter__(self):
        return iter(self.mlunit_list)
    
    def __getitem__(self, idx):
        return self.mlunit_list[idx]
    
    def __len__(self):
        return len(self.mlunit_list)
    