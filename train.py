#!python3.9

if __name__ == "__main__":
    from src.utils.OutputDirectoryManager import OutputDirectoryManager
    from src.trainer.YamlReadingTrainer import YamlTrainer
    from src.utils import replace_value
    
    import yaml
    import pathlib
    import sys, math

    from multiprocessing import Process

    import torch
    if not torch.cuda.is_available():
        print("Warning: cuda is not available")

    # a1: experimets file name
    # a2: index of overwrite
    # a3: index of device
    
    # 拡張子を判定して自動で返す
    def correct_path(dir: str, name: str) -> pathlib.Path:
        if name.endswith(".yml"):
            return pathlib.Path(dir) / name
        else:
            return pathlib.Path(dir) / "{}.yml".format(name)
    
    # 実験用のパラメータを指定するためのexperimentsのファイル名を得る。
    if len(sys.argv) >= 2 :
        experiments_filename = sys.argv[1]
    else :
        with open("filename.yml", mode="r") as f:
            experiments_filename: str = yaml.safe_load(f)["filename"]
    
    experiments_path = correct_path("configs/experiments" , experiments_filename)
    with open(experiments_path, mode="r") as f:
        experiments: dict = yaml.safe_load(f)

    assert "_hparams_" in experiments
    
    # load conifgs
    hparam_name = experiments.pop("_hparams_")
    overwrite_name = experiments.pop("_overwrites_", None)
    output_name = experiments.pop("_outputname_", "debug")

    work_pos = int(sys.argv[2]) if len(sys.argv) >= 3 else None
    dev_pos = int(sys.argv[3]) if len(sys.argv) >= 4 else None

    # hparam fileの位置を指定
    hparams_path = correct_path("configs/hparams", hparam_name)
    
    if overwrite_name is not None:
        overwrite_path = correct_path("configs/overwrite", overwrite_name)
        with open(overwrite_path, mode="r") as f:
            overwrite: dict = yaml.safe_load(f)

        iterator: list = overwrite.pop("_iterate_", None)

        if iterator is not None:    
            def replace_values(overwrite: dict, replace_dict: dict):
                do = overwrite
                for key, value in replace_dict.items():
                    do = replace_value(do, key, value)
                return do

            if work_pos is None:
                overwrites = [replace_values(overwrite, replace_dict) for replace_dict in iterator]
            else :
                overwrites = [replace_values(overwrite, iterator[work_pos])]
        else :
            overwrites = [overwrite]
    else :
        overwrites = [{}]
        
    device = None    
    if experiments.pop("_deviceselect_", True):
        if dev_pos is not None:
            device = torch.device("cuda:{}".format(dev_pos))
        elif work_pos is not None:
            device = torch.device("cuda:{}".format(work_pos))
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else :
            device = None
        
    if isinstance(output_name, list) and len(overwrites) != len(output_name):
        print("Warning: output_name length is different with overwrite length.")

    print("device is {}".format(device))

    odm = OutputDirectoryManager(output_dir= "output")

    
    processes = []
    for i, ow in enumerate(overwrites):

        if isinstance(output_name, list) and work_pos is not None:
            o_name = output_name[work_pos]
        elif isinstance(output_name, list):
            o_name = output_name[i]
        elif isinstance(output_name, str):
            o_name = output_name
        elif output_name is None:
            o_name = None
        else :
            raise NotImplementedError

        trainer = YamlTrainer(
            yaml_path= hparams_path,
            overwrite_dict= ow
        )
        
        odm.call(
            f = trainer.train,
            out_name = o_name,
            device= device,
            **experiments,
        )
                    
            
    
        