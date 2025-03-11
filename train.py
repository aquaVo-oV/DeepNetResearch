#!python3.9

if __name__ == "__main__":
    from src.utils.OutputDirectoryManager import OutputDirectoryManager
    from src.trainer.SimpleTrainier import SimpleTrainer
    from src.utils import replace_values
    from src.trainer.MLUnitListFromYaml import MLUnitListFromYaml
    import yaml
    import pathlib
    import sys, math


    import torch
    if not torch.cuda.is_available():
        print("Warning: cuda is not available")

    # a1: experimets file name
    # a2: index of unit_list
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
        with open("filename.yml", mode="r" ) as f:
            experiments_filename: str = yaml.safe_load(f)["filename"]
    
    experiments_path = correct_path("configs/experiments" , experiments_filename)
    with open(experiments_path, mode="r") as f:
        experiments: dict = yaml.safe_load(f)

    assert "_hparams_" in experiments
    
    unit_pos = int(sys.argv[2]) if len(sys.argv) >= 3 else None
    dev_pos = int(sys.argv[3]) if len(sys.argv) >= 4 else None

    # load conifgs
    hparam_name = experiments.pop("_hparams_")
    output_names = experiments.pop("_outputname_", "debug")

    # hparam fileの位置を指定
    hparams_path = correct_path("configs/hparams", hparam_name)
        
    # デバイスの選択
    device = None    
    if experiments.pop("_deviceselect_", True):
        if dev_pos is not None:
            device = torch.device("cuda:{}".format(dev_pos))
        elif unit_pos is not None:
            device = torch.device("cuda:{}".format(unit_pos))
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else :
            device = None
        
    print("device is {}".format(device))

    # ファイル読み込み
    unit_list = MLUnitListFromYaml(yaml_path= hparams_path)
    # 出力ディレクトリの管理
    odm = OutputDirectoryManager(output_dir= "output")
    
     
    if isinstance(output_names, list) and unit_pos is not None:
        output_names = [output_names[unit_pos]]
        unit_list = [unit_list[unit_pos]]
    elif isinstance(output_names, str):
        output_names = (output_names for _ in unit_list)
    elif output_names is None:
        output_names = (None for _ in unit_list)
    
    if len(unit_list) != len(output_names):
        print("Warning: No same lengthes of unitlist and output_name.")  
        
    for i, (unit, o_name) in enumerate(zip(unit_list, output_names)):
        
        trainer = SimpleTrainer(
            unit= unit
        )
        
        # hparamsファイルの内容を保存
        with open(hparams_path, mode="r") as f:
            hparam_content = f.read()
        odm.save_file("hparams.yml", hparam_content)

        odm.call(
            f = trainer.train,
            out_name = o_name,
            device= device,
            **experiments,
        )