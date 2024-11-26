import einops.layers
import einops.layers.torch
import torch.utils.data
import pathlib
from PIL import Image
import torchvision
import einops

class RawPathFinderDataset(torch.utils.data.Dataset):
    """Path Finder dataset."""

    # There's an empty file in the dataset
    blacklist = {"pathfinder32/curv_baseline/imgs/0/sample_172.png"}

    def __init__(self, data_dir: str, transform=None):
        """
        Args:
            data_dir (string): Directory with all the images.
            transform (callable, optional): Optional transform to be applied
                on a sample.
        """
        self.data_dir = pathlib.Path(data_dir)

        assert self.data_dir.is_dir(), f"data_dir {str(self.data_dir)} does not exist"
        self.transform = transform
        samples = []
        #for diff_level in ['curv_baseline', 'curv_contour_length_9', 'curv_contour_length_14']:
        for diff_level in ["curv_contour_length_14"]:
            path_list = sorted(
                list((self.data_dir / diff_level / "metadata").glob("*.npy")),
                key=lambda path: int(path.stem),
            )
            assert path_list, "No metadata found"
            for metadata_file in path_list:
                with open(metadata_file, "r") as f:
                    for metadata in f.read().splitlines():
                        metadata = metadata.split()
                        image_path = pathlib.Path(diff_level) / metadata[0] / metadata[1]
                        if (
                            str(pathlib.Path(self.data_dir.stem) / image_path)
                            not in self.blacklist
                        ):
                            label = int(metadata[3])
                            samples.append((image_path, label))
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, target = self.samples[idx]
        # https://github.com/pytorch/vision/blob/9b29f3f22783112406d9c1a6db47165a297c3942/torchvision/datasets/folder.py#L247
        with open(self.data_dir / path, "rb") as f:
            sample = Image.open(f).convert("L")  # Open in grayscale
        if self.transform is not None:
            sample = self.transform(sample)
        return sample, target

class PathfinderDataset(torch.utils.data.Dataset):
    def __init__(
            self,
            train: bool,
            val_split: float = 0.1,
            test_split: float = 0.1,
            seed: int = 4444,
            ):
        transform = torchvision.transforms.Compose([
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(mean=0.5, std=0.5),
            einops.layers.torch.Rearrange("1 h w -> (h w) 1")
        ])
        torch.multiprocessing.set_sharing_strategy("file_system")
        dataset = RawPathFinderDataset(data_dir= "resource/pathfinder32", transform= transform)

        len_dataset = len(dataset)
        val_len = int(val_split * len_dataset)
        test_len = int(test_split * len_dataset)
        train_len = len_dataset - val_len - test_len
        (
            self.dataset_train,
            self.dataset_val,
            self.dataset_test,
        ) = torch.utils.data.random_split(
            dataset,
            [train_len, val_len, test_len],
            generator=torch.Generator().manual_seed(seed),
        )

        if train:
            self.use_dataset = self.dataset_train
            del self.dataset_val
            del self.dataset_test
        else :
            self.use_dataset = self.dataset_val
            del self.dataset_train
            del self.dataset_test

    def __len__(self):
        return len(self.use_dataset)

    def __getitem__(self, idx):
        return self.use_dataset[idx]

def test():
    dataset = PathfinderDataset(train= True)
    loader = torch.utils.data.DataLoader(
        dataset= dataset,
        batch_size= 4,
        shuffle= True
    )
    for n, tpl in enumerate(loader):
        src: torch.Tensor = 126 * (tpl[0] + 1)
        tgt: torch.Tensor = tpl[1]
        pict: torch.Tensor = einops.rearrange(src[0], "(h w) 1 -> h w", h = 32)
        picture = Image.fromarray(pict.to(torch.int32).numpy()).convert("RGB")
        picture.save(f"n{n}_{tgt[0]}.bmp")
        
        if n > 5: break
