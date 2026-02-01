## Overview

Generating high-quality synthetic images is critical in domains with limited labeled data, such as medical imaging or industrial defect detection. This project implements a Deep Convolutional GAN (DCGAN) that:

Learns to generate realistic images from noise.

Can be trained on multiple datasets beyond MNIST.

Offers a user-friendly Streamlit front end to generate and download images on demand.

Includes a full training pipeline with checkpoint saving and generated image previews.

## Features

Trainable on Custom Datasets: Replace MNIST with X-ray images, defect images, or any grayscale dataset.

Image Generation: Generate a user-specified number of synthetic images.

Downloadable Images: Users can download the generated images directly from the interface.

Checkpoint Saving: Save GAN generator and discriminator checkpoints to resume training.

Flexible Architecture: Easily modify latent dimension, image size, and channels.

Front-End Interface: Streamlit app for interactive image generation without coding.

Portfolio Ready: Demonstrates data science, deep learning, and deployment skills.


## Project Structure


synthetic-image-generator/

│

├── checkpoints/                 # Saved GAN models during training

├── generated/                   # Generated images per epoch

├── models/

│   ├── generator.py             # GAN Generator model

│   └── discriminator.py         # GAN Discriminator model

├── training/

│   └── train_gan.py             # Training script with checkpoint and image saving

├── generate_images.py           # Script to generate images from trained model

├── app.py                       # Streamlit front-end app

├── README.md

└── requirements.txt


## Technologies & Libraries

Python 3.10+

PyTorch (Deep Learning)

NumPy & PIL (Data handling & image processing)

Matplotlib (Visualization)

Streamlit (Web interface for user interaction)

## Installation & Setup

Clone the repository:

git clone https://github.com/PROFBEN10/synthetic-image-generator.git
cd synthetic-image-generator


## Install dependencies:

python -m pip install -r requirements.txt


Create necessary folders:

mkdir checkpoints generated


## Train the GAN:

python -m training.train_gan


Training saves generator checkpoints in checkpoints/ and example generated images in generated/.

## Generate images with the script:

python generate_images.py


Enter the number of images you want. Images will be saved in generated/.

## Run the Streamlit front-end:

streamlit run app.py


The app allows you to interactively generate multiple images and download them.

## How It Works

Training Pipeline

Generator and Discriminator are defined in models/.

train_gan.py handles:

Loading dataset (MNIST by default)

Training GAN for N epochs

Saving checkpoints and sample generated images

Loss metrics (D Loss and G Loss) are printed for monitoring.

## Image Generation

generate_images.py loads the latest generator checkpoint.

Users input the number of synthetic images to generate.

Images are saved in generated/.

Streamlit Front-End

## Interactive UI to:

Select number of images

Generate images from the trained generator

Preview and download images

Handles GPU/CPU automatically.

Extending to Other Datasets

## The GAN can be retrained for:

Medical Imaging: X-rays, MRI slices, CT scans.

Industrial Defects: Images of defective products for manufacturing.

Handwritten Characters: Alphabets, symbols, custom digits.

Any Grayscale Dataset: Simply provide images in dataset/ and adjust image_size in train_gan.py and generator.

## Steps to train on a new dataset:

Replace MNIST loader in train_gan.py with a PyTorch Dataset of your custom images.

Adjust IMAGE_SIZE and CHANNELS in generate_images.py and app.py according to your dataset.

Train the GAN to generate synthetic images in your domain.

## Usage Example


## Training:

python -m training.train_gan


Generate 16 Images:

python generate_images.py
Enter number of images to generate: 16


## Streamlit Front-End:

streamlit run app.py


Select number of images

Click Generate

Click Download to save generated images

## Portfolio Highlights

End-to-end Deep Learning project.

Realistic GAN image generation.

Interactive front-end for demo purposes.

Flexible enough to adapt to medical imaging, industrial defects, or custom datasets.

Demonstrates data preparation, model training, inference, and deployment.

## Future Improvements

Support multi-channel images (RGB).

Add progressive GAN for higher resolution images.

Deploy on cloud with GPU support for faster inference.

Add batch download functionality for Streamlit app.
