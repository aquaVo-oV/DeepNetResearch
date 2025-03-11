from src.datasets.download_lra import download_lra
from src.datasets.lra_dataset import get_lra_datasets

def test_lra():
    # Download dataset
    download_lra()
    
    # Test loading datasets
    tasks = ["listops", "text", "retrieval", "image", "pathfinder"]
    
    for task in tasks:
        print(f"\nTesting {task} dataset...")
        datasets = get_lra_datasets(task)
        
        for split, dataset in datasets.items():
            print(f"{split} set size: {len(dataset)}")
            sample = dataset[0]
            print(f"Sample input shape: {sample[0].shape}")
            print(f"Sample target: {sample[1]}")

if __name__ == "__main__":
    test_lra()