"""Convolutional variational autoencoder with a two-dimensional latent space."""

import torch
import torch.nn as nn


class VAE(nn.Module):
    def __init__(self, latent_dim=2):
        super().__init__()
        self.latent_dim = latent_dim

        # Encoder: (B, 1, 28, 28) -> (B, 128, 7, 7).
        self.encoder_features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.mean_head = nn.Conv2d(128, latent_dim, kernel_size=7)
        self.logvar_head = nn.Conv2d(128, latent_dim, kernel_size=7)

        # Decoder: (B, latent_dim) -> (B, 1, 28, 28).
        self.decoder_layers = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 128, kernel_size=7),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 1, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),
        )

    def encoder(self, x):
        features = self.encoder_features(x)
        # The heads emit (B, latent_dim, 1, 1); there is no output activation.
        mean = self.mean_head(features).flatten(start_dim=1)
        logvar = self.logvar_head(features).flatten(start_dim=1)
        return mean, logvar

    def encode(self, x):
        return self.encoder(x)

    @staticmethod
    def reparameterization(mean, logvar):
        """Sample z using the predicted log variance (log sigma squared)."""
        std = torch.exp(0.5 * logvar)
        epsilon = torch.randn_like(std)
        return mean + std * epsilon

    def decoder(self, z):
        if z.ndim == 2:
            z = z.view(z.shape[0], self.latent_dim, 1, 1)
        return self.decoder_layers(z)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mean, logvar = self.encode(x)
        z = self.reparameterization(mean, logvar)
        reconstruction = self.decode(z)
        return reconstruction, mean, logvar
