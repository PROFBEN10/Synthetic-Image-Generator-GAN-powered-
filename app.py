import streamlit as st
import torch
import zipfile
import io
import matplotlib.pyplot as plt
from generate_images import generate_images

st.set_page_config(page_title="Synthetic Image Generator", layout="centered")

st.title("🧠 GAN-Powered Synthetic Image Generator")
st.write("Generate synthetic handwritten digits trained on MNIST.")

num_images = st.slider(
    "Number of images to generate",
    min_value=1,
    max_value=25,
    value=9
)

if st.button("Generate Images"):
    with st.spinner("Generating synthetic images..."):
        images = generate_images(num_images)

    st.success("Images generated successfully!")

    cols = st.columns(3)
    image_buffers = []

    for i, img in enumerate(images):
        img_np = img.squeeze().cpu().numpy()

        fig, ax = plt.subplots()
        ax.imshow(img_np, cmap="gray")
        ax.axis("off")

        buf = io.BytesIO()
        plt.savefig(buf, format="png", bbox_inches="tight")
        buf.seek(0)
        image_buffers.append((f"image_{i+1}.png", buf))

        cols[i % 3].image(img_np, caption=f"Image {i+1}", clamp=True)
        plt.close(fig)

    # ZIP DOWNLOAD
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
        for filename, buffer in image_buffers:
            zip_file.writestr(filename, buffer.read())

    zip_buffer.seek(0)

    st.download_button(
        label="⬇️ Download All Images (ZIP)",
        data=zip_buffer,
        file_name="synthetic_images.zip",
        mime="application/zip"
    )
