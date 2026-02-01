import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torchvision.utils import save_image
from models.generator import Generator
from models.discriminator import Discriminator

# -----------------------------
# Configurations
# -----------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LATENT_DIM = 100
IMG_SIZE = 28
CHANNELS = 1
BATCH_SIZE = 32
EPOCHS = 5
SAVE_INTERVAL = 1  # save images/checkpoints every n epochs

# Directories
os.makedirs("checkpoints", exist_ok=True)
os.makedirs("generated", exist_ok=True)

# -----------------------------
# Dataset
# -----------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

dataset = datasets.MNIST(root="data", train=True, transform=transform, download=True)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# -----------------------------
# Models
# -----------------------------
generator = Generator(LATENT_DIM, CHANNELS, IMG_SIZE).to(DEVICE)
discriminator = Discriminator(CHANNELS, IMG_SIZE).to(DEVICE)

# Loss and optimizers
criterion = nn.BCELoss()
optimizer_G = optim.Adam(generator.parameters(), lr=0.0002)
optimizer_D = optim.Adam(discriminator.parameters(), lr=0.0002)

# -----------------------------
# Training loop
# -----------------------------
for epoch in range(EPOCHS):
    for i, (imgs, _) in enumerate(dataloader):
        real_imgs = imgs.to(DEVICE)
        batch_size = real_imgs.size(0)

        # Adversarial ground truths
        valid = torch.ones(batch_size, 1, device=DEVICE)
        fake = torch.zeros(batch_size, 1, device=DEVICE)

        # -----------------
        # Train Generator
        # -----------------
        optimizer_G.zero_grad()
        z = torch.randn(batch_size, LATENT_DIM, device=DEVICE)
        gen_imgs = generator(z)
        g_loss = criterion(discriminator(gen_imgs), valid)
        g_loss.backward()
        optimizer_G.step()

        # -----------------
        # Train Discriminator
        # -----------------
        optimizer_D.zero_grad()
        real_loss = criterion(discriminator(real_imgs), valid)
        fake_loss = criterion(discriminator(gen_imgs.detach()), fake)
        d_loss = (real_loss + fake_loss) / 2
        d_loss.backward()
        optimizer_D.step()

        if i % 200 == 0:
            print(f"Epoch [{epoch+1}/{EPOCHS}], Batch [{i}/{len(dataloader)}] | D Loss: {d_loss.item():.4f} | G Loss: {g_loss.item():.4f}")

    # Save sample images and checkpoint
    if (epoch + 1) % SAVE_INTERVAL == 0:
        generator.eval()
        with torch.no_grad():
            fixed_noise = torch.randn(16, LATENT_DIM, device=DEVICE)
            fake_samples = generator(fixed_noise)
            fake_samples = (fake_samples + 1) / 2  # Denormalize
            save_image(fake_samples, f"generated/epoch_{epoch+1}.png", nrow=4)
        torch.save(generator.state_dict(), f"checkpoints/generator_epoch_{epoch+1}.pth")
        generator.train()
