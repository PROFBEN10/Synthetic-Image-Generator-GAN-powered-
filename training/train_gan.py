import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import os
from models.generator import Generator
from models.discriminator import Discriminator

# ----------------------
# CONFIG
# ----------------------
EPOCHS = 5                # change as needed
BATCH_SIZE = 32
LEARNING_RATE = 0.0002
LATENT_DIM = 100
IMAGE_SIZE = 28           # MNIST default
CHANNELS = 1
CHECKPOINT_DIR = "checkpoints"

# Ensure checkpoint directory exists
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ----------------------
# DATA
# ----------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

dataset = datasets.MNIST(root="data", train=True, download=True, transform=transform)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# ----------------------
# MODEL
# ----------------------
generator = Generator(latent_dim=LATENT_DIM).to(DEVICE)
discriminator = Discriminator().to(DEVICE)

adversarial_loss = nn.BCELoss()

optimizer_G = optim.Adam(generator.parameters(), lr=LEARNING_RATE, betas=(0.5, 0.999))
optimizer_D = optim.Adam(discriminator.parameters(), lr=LEARNING_RATE, betas=(0.5, 0.999))

# ----------------------
# TRAINING
# ----------------------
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
        g_loss = adversarial_loss(discriminator(gen_imgs), valid)
        g_loss.backward()
        optimizer_G.step()

        # -----------------
        # Train Discriminator
        # -----------------
        optimizer_D.zero_grad()
        real_loss = adversarial_loss(discriminator(real_imgs), valid)
        fake_loss = adversarial_loss(discriminator(gen_imgs.detach()), fake)
        d_loss = (real_loss + fake_loss) / 2
        d_loss.backward()
        optimizer_D.step()

    print(f"Epoch [{epoch+1}/{EPOCHS}] | D Loss: {d_loss.item():.4f} | G Loss: {g_loss.item():.4f}")

# ----------------------
# SAVE ONLY THE FINAL GENERATOR
# ----------------------
final_checkpoint = os.path.join(CHECKPOINT_DIR, f"generator_epoch_{EPOCHS}.pth")
torch.save(generator.state_dict(), final_checkpoint)
print(f"✅ Training finished. Generator saved at: {final_checkpoint}")
