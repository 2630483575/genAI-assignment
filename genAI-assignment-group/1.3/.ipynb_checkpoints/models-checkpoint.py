"""
DCGAN Model Definitions for MNIST Digit Generation

This module contains the Generator and Discriminator architectures
following the Deep Convolutional GAN (DCGAN) paper specifications.

Key Features:
- Generator: Upsamples from 100-dim noise to 28x28 grayscale images
- Discriminator: Downsampling CNN for binary real/fake classification
- Weight initialization following DCGAN paper recommendations
"""

from typing import Tuple

import torch
import torch.nn as nn


class DCGANGenerator(nn.Module):
    """
    DCGAN Generator for MNIST digit generation.
    
    Architecture:
    - Input: 100-dimensional random noise vector (latent space)
    - Projection: Linear layer to 256*7*7 with BatchNorm + ReLU
    - Upsampling: ConvTranspose2d layers to reach 28x28 output
    - Output: Tanh activation for [-1, 1] range
    
    The generator learns to map random noise to realistic MNIST digits
    through a series of upsampling operations.
    """
    def __init__(self, latent_dim: int = 100, base_channels: int = 64):
        super().__init__()
        self.latent_dim = latent_dim

        # Project and reshape: (N, latent_dim) -> (N, 256, 7, 7)
        self.project = nn.Sequential(
            nn.Linear(latent_dim, 256 * 7 * 7),
            nn.BatchNorm1d(256 * 7 * 7),
            nn.ReLU(True),
        )

        # Upsample to 14x14 then 28x28
        self.conv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.Conv2d(64, 1, kernel_size=3, stride=1, padding=1),
            nn.Tanh(),  # output in [-1, 1]
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.project(z)
        x = x.view(x.size(0), 256, 7, 7)
        x = self.conv(x)
        return x


class DCGANDiscriminator(nn.Module):
    """
    DCGAN Discriminator for MNIST digit classification.
    
    Architecture:
    - Input: 28x28 grayscale images
    - Downsampling: Conv2d layers with LeakyReLU activation
    - Classification: Linear layer for binary real/fake classification
    
    The discriminator learns to distinguish between real MNIST digits
    and generated samples from the generator.
    """
    def __init__(self, base_channels: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            # (N,1,28,28) -> (N,64,14,14)
            nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            # (N,64,14,14) -> (N,128,7,7)
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 7 * 7, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x)
        logits = self.classifier(h)
        return logits.squeeze(1)


def weights_init(module: nn.Module) -> None:
    """
    Initialize weights following DCGAN paper specifications.
    
    Weight initialization strategy:
    - Conv layers: Normal(0, 0.02)
    - BatchNorm: Normal(1, 0.02) for weights, Constant(0) for bias
    - Linear: Normal(0, 0.02)
    
    This initialization helps with training stability and convergence.
    """
    classname = module.__class__.__name__
    if classname.find("Conv") != -1:
        nn.init.normal_(module.weight.data, 0.0, 0.02)
        if getattr(module, "bias", None) is not None and module.bias is not None:
            nn.init.constant_(module.bias.data, 0.0)
    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(module.weight.data, 1.0, 0.02)
        nn.init.constant_(module.bias.data, 0.0)
    elif classname.find("Linear") != -1:
        nn.init.normal_(module.weight.data, 0.0, 0.02)
        if getattr(module, "bias", None) is not None and module.bias is not None:
            nn.init.constant_(module.bias.data, 0.0)


