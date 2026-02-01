import torch
import os
from models.generator import Generator

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LATENT_DIM = 100
CHECKPOINT = "checkpoints/generator_epoch_5.pth"

def load_generator():
    if not os.path.exists(CHECKPOINT):
        raise FileNotFoundError(f"No generator checkpoint found at {CHECKPOINT}")

    generator = Generator(latent_dim=LATENT_DIM).to(DEVICE)
    generator.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
    generator.eval()
    return generator

def generate_images(num_images):
    generator = load_generator()

    noise = torch.randn(num_images, LATENT_DIM).to(DEVICE)
    with torch.no_grad():
        images = generator(noise)

    return images
