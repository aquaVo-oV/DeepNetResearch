from typing import Iterable
import torch.utils
import torch.utils.data
import torch, torchaudio
import pathlib

class MakeSoundTransformerDataset_oto(torch.utils.data.Dataset):
    def __init__(
            self,
            path_src: pathlib.Path,
            path_tgt: pathlib.Path,
            length: int,
            offset: int = 0,
            limit: int = -1,
            strict_sampling_rate:int = None
            ):
        
        self.length = length
        self.limit = limit
        self.offset = offset

        self.path_src = pathlib.Path(path_src).expanduser()
        self.path_tgt = pathlib.Path(path_tgt).expanduser()
        assert self.path_src.is_file(), f"data_dir {str(self.path_src)} does not exist"
        assert self.path_tgt.is_file(), f"data_dir {str(self.path_src)} does not exist"
        
        src_wave, src_sampling_rate = torchaudio.load(self.path_src)
        tgt_wave, tgt_sampling_rate = torchaudio.load(self.path_tgt)

        assert src_sampling_rate == tgt_sampling_rate
        if strict_sampling_rate is not None:
            assert src_sampling_rate == strict_sampling_rate

        self.src = src_wave
        self.src_sampling_rate = src_sampling_rate
        self.tgt = tgt_wave
        self.tgt_sampling_rate = tgt_sampling_rate

    def __len__(self):
        if self.limit > 0:
            return (self.limit - self.offset) // self.length
        else :
            return (self.src.shape[1] - self.offset) // self.length

    def __getitem__(self, idx: int):
        start = self.offset + self.length * idx
        end = self.offset + self.length * (idx + 1)
        split_src = self.src[:, start: end].transpose(0, 1)
        split_tgt = self.tgt[:, start: end].transpose(0, 1)
        return split_src, split_tgt
    

names = [
    "pokemon.wav",
    "zelda.wav",
    "kirby.wav",
    "mario.wav",
    "jazz1.wav",
    "houkago.wav",
    "kurumi.wav",
    "rokutyou.wav",
    ]

class SoundTransformDataset(torch.utils.data.ConcatDataset):
    def __init__(
            self,
            train: bool
        ) -> None:
        if train :
            datasets = [
                MakeSoundTransformerDataset_oto(
                    path_src = pathlib.Path("wave_to_dataset") / "organ_ghost" / name,
                    path_tgt = pathlib.Path("wave_to_dataset") / "organ_synth" / name,
                    length= 22050 // 8,
                )
                for name in names
            ]
        else :
            datasets = [
                MakeSoundTransformerDataset_oto(
                path_src = pathlib.Path("wave_to_dataset") / "organ_ghost" / "mii.wav",
                path_tgt = pathlib.Path("wave_to_dataset") / "organ_synth" / "mii.wav",
                length= 22050 // 8,
                )
            ]

        super().__init__(datasets= datasets)