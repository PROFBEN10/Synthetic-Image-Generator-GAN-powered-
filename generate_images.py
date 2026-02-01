import os
import torch
from torchvision.utils import save_image
from models.generator import Generator

# Config
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LATENT_DIM = 100
IMG_SIZE = 28
CHANNELS = 1
CHECKPOINT = "checkpoints/generator_epoch_5.pth"  # replace 5 with your latest epoch

# Create folder
os.makedirs("generated_images", exist_ok=True)

def load_generator():
    if not os.path.exists(CHECKPOINT):
        raise FileNotFoundError(f"No generator checkpoint found at {CHECKPOINT}! Train first.")
    generator = Generator(LATENT_DIM, CHANNELS, IMG_SIZE).to(DEVICE)
    generator.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
    generator.eval()
    return generator

def generate_images(num_images=16):
    generator = load_generator()
    with torch.no_grad():
        z = torch.randn(num_images, LATENT_DIM, device=DEVICE)
        imgs = generator(z)
        imgs = (imgs + 1) / 2  # denormalize
        for idx, img in enumerate(imgs):
            save_image(img, f"generated_images/image_{idx+1}.png")
    print(f"{num_images} images saved in generated_images/")

if __name__ == "__main__":
    n = int(input("Enter number of images to generate: "))
    generate_images(n)
