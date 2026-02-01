import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

class XRayDataset(Dataset):
    def __init__(self, image_dir, image_size=64):
        self.image_dir = image_dir
        self.image_files = os.listdir(image_dir)

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.image_files[idx])
        image = Image.open(img_path).convert("L")
        image = self.transform(image)
        return image
