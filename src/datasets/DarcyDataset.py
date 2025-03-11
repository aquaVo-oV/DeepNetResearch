#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
DarcyDataset:
  resource/darcyフォルダ内のデータを読み込み、fdata.csv, udata.csv, posdata.csvの内容を、
  それぞれf_bd, u_bd, boundとして提供するPyTorchのDatasetクラス。

  ※各CSVファイルの各行はfloatに変換されます。特に、posdata.csvは
  x1, y1, x2, y2, ... の平坦な形式で格納されているため、各行を[[x1, y1], [x2, y2], ...]の形に変換します。
  データはtorch.FloatTensorとして出力されます。
"""

import csv
from pathlib import Path
import torch
from torch.utils.data import Dataset

class DarcyDataset(Dataset):
    def __init__(
        self,
        data_dir="resource/darcy_1000",
        train = True,
        val_split = 0.1,
        ) -> None:
        """
        Args:
            data_dir (str): データを読み込むディレクトリのパス。デフォルトは "resource/darcy"。
        """
        self.data_dir = Path(data_dir)
        self.f_bd = None
        self.u_bd = None
        self.bound = None
        self.train = train
        self.load_data()
        self.train_count = int(len(self.f_bd) * (1 - val_split))
        self.val_count = len(self.f_bd) - self.train_count        

    def load_data(self):
        """指定されたディレクトリからCSVファイルを読み込み、各行をfloat値のリストに変換してデータをロードする。
        posdata.csvは平坦なリストになっているので、2要素ずつのペアのリストに変換します。
        """
        if not self.data_dir.exists():
            raise FileNotFoundError(f"ディレクトリ {self.data_dir} が存在しません")
        
        # fdata.csv -> f_bd (各値をfloatに変換)
        fdata_path = self.data_dir / "fdata.csv"
        if not fdata_path.exists():
            raise FileNotFoundError(f"ファイル {fdata_path} が存在しません")
        with fdata_path.open('r', encoding='utf-8') as f:
            reader = csv.reader(f)
            self.f_bd = [list(map(float, row)) for row in reader]
        
        # udata.csv -> u_bd (各値をfloatに変換)
        udata_path = self.data_dir / "udata.csv"
        if not udata_path.exists():
            raise FileNotFoundError(f"ファイル {udata_path} が存在しません")
        with udata_path.open('r', encoding='utf-8') as f:
            reader = csv.reader(f)
            self.u_bd = [list(map(float, row)) for row in reader]
        
        # posdata.csv -> bound (各値をfloatに変換し、2要素ずつのペアに変換)
        posdata_path = self.data_dir / "posdata.csv"
        if not posdata_path.exists():
            raise FileNotFoundError(f"ファイル {posdata_path} が存在しません")
        with posdata_path.open('r', encoding='utf-8') as f:
            reader = csv.reader(f)
            self.bound = []
            for row in reader:
                float_row = list(map(float, row))
                if len(float_row) % 2 != 0:
                    raise ValueError(f"posdata.csvの行は偶数の個数の値でなければなりません。現在の長さ: {len(float_row)}")
                paired = [float_row[i:i+2] for i in range(0, len(float_row), 2)]
                self.bound.append(paired)
        
        # 各CSVファイルの行数が同一であることをチェックする
        n = len(self.f_bd)
        assert len(self.u_bd) == n, f"udata.csvの行数({len(self.u_bd)})がfdata.csvの行数({n})と一致しません"
        assert len(self.bound) == n, f"posdata.csvの行数({len(self.bound)})がfdata.csvの行数({n})と一致しません"
        
        # インデックス0のデータのテンソルの形状が一致しているか確認する
        if n > 0:
            shape_f = len(self.f_bd[0])
            shape_u = len(self.u_bd[0])
            shape_bound = len(self.bound[0])
            assert shape_f == shape_u == shape_bound, (
                f"インデックス0のデータの形状が一致していません: fdata={shape_f}, udata={shape_u}, posdata={shape_bound}"
            )

    def __len__(self):
        """fdata.csvの行数をDatasetの長さとして返す。"""
        if self.train:
            return self.train_count if self.f_bd is not None else 0
        else :
            return self.val_count if self.f_bd is not None else 0

    def __getitem__(self, index):
        """
        指定されたインデックスのf_bd, u_bd, boundの各要素をtorch.FloatTensorとして返す。

        Returns:
            tuple: (torch.tensor(f_bd[index]), torch.tensor(u_bd[index]), torch.tensor(bound[index]))
        """
        offset = 0 if self.train else self.train_count
        index = offset + index
        f_tensor = torch.tensor(self.f_bd[index], dtype=torch.float32)
        u_tensor = torch.tensor(self.u_bd[index], dtype=torch.float32)
        bound_tensor = torch.tensor(self.bound[index], dtype=torch.float32)
        return (f_tensor, u_tensor, bound_tensor)

if __name__ == "__main__":
    # 簡単なテスト
    dataset = DarcyDataset()
    print(f"データ数: {len(dataset)}")
    for i in range(len(dataset)):
        f_val, u_val, bound_val = dataset[i]
        print(f"Index {i}: fdata = {f_val}, udata = {u_val}, posdata = {bound_val}")