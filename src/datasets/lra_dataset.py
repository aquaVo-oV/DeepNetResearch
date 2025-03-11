import os
import tarfile
import logging
import requests
import shutil
from torch.utils.data import Dataset

class LongRangeArenaDataset(Dataset):
    def __init__(self, task="text", split="train", root="resource", download=True, transform=None, debug=False):
        """
        LRAデータセットを扱うPyTorch用Datasetクラスです。

        Args:
            task (str): 利用するタスク。例："listops", "text", "retrieval", "image", "pathfinder"
            split (str): データの分割。例："train" または "test"
            root (str): データセットを保存するルートディレクトリのパス
            download (bool): Trueの場合、データが存在しなければダウンロードします
            transform (callable, optional): サンプルに適用する前処理関数
            debug (bool): Trueの場合、デバッグ情報を詳細に出力します
        """
        self.task = task
        self.split = split
        self.root = root
        self.download = download
        self.transform = transform
        self.debug = debug
        self.data = []

        if self.debug:
            logging.basicConfig(level=logging.DEBUG)
            logging.debug(f"LongRangeArenaDataset初期化: task={task}, split={split}, root={root}, download={download}")
        
        dataset_folder = self._get_dataset_folder()
        # 指定されている場合は既存のデータセットフォルダを削除して再ダウンロード
        if download:
            if os.path.exists(dataset_folder):
                if self.debug:
                    logging.debug(f"既存のデータセットフォルダを削除: {dataset_folder}")
                shutil.rmtree(dataset_folder)
            self._download_dataset()
        
        self._load_data()
    
    def _get_dataset_folder(self):
        """タスクに対応するデータセットフォルダのパスを返す"""
        return os.path.join(self.root, "lra", self.task)

    def _download_dataset(self):
        """指定されたタスクのデータセットをダウンロードし、展開します。"""
        dataset_folder = self._get_dataset_folder()
        os.makedirs(dataset_folder, exist_ok=True)
        if self.debug:
            logging.debug(f"データセットフォルダ作成完了: {dataset_folder}")

        # 公式の指示に従い、まずgsutilでダウンロードを試みる
        gs_release = "gs://long-range-arena/lra_release"
        fallback_url = "https://storage.googleapis.com/long-range-arena/lra_release.gz"
        tar_path = os.path.join(dataset_folder, "lra_release.gz")
        download_success = False

        try:
            import subprocess
            if self.debug:
                logging.debug("gsutilを使用してデータセットのダウンロードを試みています...")
            # gsutil cp でローカルにダウンロードします
            subprocess.check_call(["gsutil", "cp", gs_release, tar_path])
            download_success = True
        except Exception as e:
            if self.debug:
                logging.debug(f"gsutilによるダウンロードに失敗しました: {e}")

        if not download_success:
            try:
                if self.debug:
                    logging.debug(f"代替URLからデータセットをダウンロード中: {fallback_url}")
                response = requests.get(fallback_url, stream=True, headers={"User-Agent": "Mozilla/5.0"})
                response.raise_for_status()
                with open(tar_path, "wb") as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                download_success = True
            except Exception as e:
                logging.error(f"代替URLからのダウンロードに失敗しました: {e}")
                if os.path.exists(dataset_folder):
                    shutil.rmtree(dataset_folder)
                raise e

        print("ダウンロード完了。データを展開中...")
        if self.debug:
            logging.debug(f"ダウンロード完了、ファイル: {tar_path}")

        try:
            with tarfile.open(tar_path, "r:gz") as tar:
                prefix_dir = f"lra_release/{self.task}/"
                prefix_file = f"lra_release/{self.task}_"
                extracted_count = 0
                for member in tar.getmembers():
                    if member.name.startswith(prefix_dir):
                        original_name = member.name
                        # プレフィックスを除去して、直接dataset_folderへ展開する
                        member.name = member.name[len(prefix_dir):]
                        tar.extract(member, path=dataset_folder)
                        extracted_count += 1
                        if self.debug:
                            logging.debug(f"Extracted {original_name} to {os.path.join(dataset_folder, member.name)}")
                    elif member.name.startswith(prefix_file):
                        original_name = member.name
                        # ファイル形式の場合、プレフィックスを除去して展開する
                        member.name = member.name[len(prefix_file):]
                        tar.extract(member, path=dataset_folder)
                        extracted_count += 1
                        if self.debug:
                            logging.debug(f"Extracted {original_name} to {os.path.join(dataset_folder, member.name)}")
                if extracted_count == 0:
                    raise ValueError(f"該当するタスク '{self.task}' のファイルがtarファイル内に見つかりませんでした。")
            print("データ展開完了。")
            if self.debug:
                logging.debug("tar.gzファイルの展開が完了しました。")
        except Exception as e:
            logging.error(f"データ展開中にエラーが発生しました: {e}")
            if os.path.exists(dataset_folder):
                shutil.rmtree(dataset_folder)
            raise e
        finally:
            if os.path.exists(tar_path):
                os.remove(tar_path)
                if self.debug:
                    logging.debug(f"削除されたtar.gzファイル: {tar_path}")
    
    def _load_data(self):
        """ダウンロード済みのデータから指定された分割のデータを読み込みます。"""
        dataset_folder = self._get_dataset_folder()
        # まず通常のファイル名をチェック
        data_file = os.path.join(dataset_folder, f"{self.split}.txt")
        if not os.path.exists(data_file):
            # 代替ファイル名として {task}_{split}.txt をチェック
            alt_file = os.path.join(dataset_folder, f"{self.task}_{self.split}.txt")
            if os.path.exists(alt_file):
                data_file = alt_file
        if self.debug:
            logging.debug(f"データ読み込み開始: {data_file}")
        
        if not os.path.exists(data_file):
            raise FileNotFoundError(f"データファイルが存在しません: {data_file}")
        
        self.data = []
        with open(data_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # タブ区切りがあれば (text, label) のタプルとして扱う
                if "\t" in line:
                    text, label = line.split("\t", 1)
                    self.data.append((text, label))
                else:
                    self.data.append(line)
        
        if self.debug:
            logging.debug(f"{len(self.data)}件のサンプルを読み込みました。")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        sample = self.data[idx]
        if self.transform:
            # サンプルが (text, label) のタプルの場合、入力部分にのみ変換を適用
            if isinstance(sample, tuple):
                text, label = sample
                sample = (self.transform(text), label)
            else:
                sample = self.transform(sample)
        return sample

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Long Range Arena Datasetのテスト")
    parser.add_argument("--task", type=str, default="text", help="タスク名: listops, text, retrieval, image, pathfinder")
    parser.add_argument("--split", type=str, default="train", help="分割名: trainまたはtest")
    parser.add_argument("--root", type=str, default="resource", help="データセットの保存先ディレクトリ")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--download", dest="download", action="store_true", help="データセットのダウンロードを実施（デフォルト）")
    group.add_argument("--no-download", dest="download", action="store_false", help="データセットのダウンロードを実施しない")
    parser.set_defaults(download=True)
    parser.add_argument("--debug", action="store_true", help="デバッグモードを有効にする")
    args = parser.parse_args()

    try:
        dataset = LongRangeArenaDataset(
            task=args.task,
            split=args.split,
            root=args.root,
            download=args.download,
            debug=args.debug
        )
        print(f"サンプル数: {len(dataset)}")
        if len(dataset) > 0:
            print("最初のサンプル:")
            print(dataset[0])
        else:
            print("データセットが空です。")
    except Exception as e:
        print(f"エラーが発生しました: {e}")