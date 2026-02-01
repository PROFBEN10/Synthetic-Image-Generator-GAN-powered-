# utils/mnist_loader.py
import os
from torchvision import datasets, transforms

def get_mnist_dataset(transform=None, download=True, data_dir="data/raw/mnist"):
    """
    Returns MNIST dataset as a PyTorch Dataset object.

    Args:
        transform (callable, optional): Optional transform to be applied
                                        on a sample. Default: None
        download (bool): Whether to download the dataset if not present
        data_dir (str): Directory to store MNIST data

    Returns:
        PyTorch Dataset
    """
    # Default transform if none provided
    if transform is None:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))  # [-1,1] normalization
        ])

    # Load MNIST dataset
    dataset = datasets.MNIST(root=data_dir, train=True, transform=transform, download=download)
    return dataset
