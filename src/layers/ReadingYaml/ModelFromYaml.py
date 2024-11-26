from copy import deepcopy
import typing
import torch

def aslist(obj):
    if isinstance(obj, list) and not isinstance(obj, str):
        return obj
    else :
        return [obj]
    

def astuple(obj):
    if isinstance(obj, tuple):
        return obj
    else :
        return (obj,)
    


class ModelFromYaml(torch.nn.Module):
    def __init__(
            self,
            layer_args: dict,
            out_names: typing.Union[list[str], str]
            ) -> None:
        super().__init__()
        # out_namesはlistで
        out_names = aslist(out_names)
        
        # dictの深いコピーを作成
        layer_args = deepcopy(layer_args)

        # _in_ と _name_ をpop
        pop_in_ = {}
        pop_name_ = {}
        for n, ld in layer_args.items():
            assert isinstance(ld, dict)
            assert "_in_" in ld
            assert "_name_" in ld
            pop_in_[n] = aslist(ld.pop("_in_"))
            pop_name_[n] = ld.pop("_name_")
            
        # TODO in C++ or library
        # ロス計算点からの距離を求める
        loss_name: str = out_names[0]
        # 長さの最大値を指定
        distance = {lname: len(layer_args) for lname in layer_args}
        # 再帰による距離の計算
        distance[loss_name] = 0
        def __reccurent(d: int, l:str):
            for ln in pop_in_[l]:
                if ln in layer_args:
                    distance[ln] = min(distance[ln], d+1)
                    __reccurent(d+1, ln)
        __reccurent(0, loss_name)
        
        
        # 出力する層の保存
        self.out_names = out_names
        # layer名に対する入力についての辞書
        self.inpname_dict = pop_in_
        # lossから遠い順に並び変え 
        self.name_seq = [
            [name for (name, value) in distance.items() if value == d] 
            for d in range(max(distance.values()) + 1)
            ]
        self.name_seq.reverse()
        # layerをまとめた辞書を作成
        from .. import registory as layer_registory
        self.layer_dict = torch.nn.ModuleDict({
            lname: layer_registory[pop_name_[lname]](**arg)
            for lname, arg in layer_args.items()
        })
                    
    def forward(self, *args):
        # 自動出力計算
        table = {str(i): arg for i, arg in enumerate(args)}
        for name_list in self.name_seq:
            # テーブルを更新しつつ計算
            table.update(
                {
                    name : self.layer_dict[name](
                        *sum((astuple(table[inp_names]) for inp_names in self.inpname_dict[name]), start=())
                        ) 
                    for name in name_list
                }
            )
        
        return tuple(table[name] for name in self.out_names)
        
        
        
