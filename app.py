import streamlit as st
import os
from generate_images import load_generator
import torch
from torchvision.utils import save_image
from io import BytesIO

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LATENT_DIM = 100

st.title("MNIST GAN Synthetic Image Generator")

num_images = st.number_input("Number of images to generate", min_value=1, max_value=100, value=16, step=1)

if st.button("Generate Images"):
    generator = load_generator()
    with torch.no_grad():
        z = torch.randn(num_images, LATENT_DIM, device=DEVICE)
        imgs = generator(z)
        imgs = (imgs + 1) / 2

        st.write("Generated Images:")
        img_bytes_list = []
        for i, img in enumerate(imgs):
            # Convert tensor to BytesIO for download
            buf = BytesIO()
            save_image(img, buf, format='PNG')
            buf.seek(0)
            img_bytes_list.append(buf)

            st.image(buf, caption=f"Image {i+1}")

        st.write("Download Images:")
        for i, buf in enumerate(img_bytes_list):
            st.download_button(
                label=f"Download Image {i+1}",
                data=buf,
                file_name=f"image_{i+1}.png",
                mime="image/png"
            )
