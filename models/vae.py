import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple
from models.base import BaseAnomalyDetector


class VAE(BaseAnomalyDetector):
    """
    Variational Autoencoder for time series anomaly detection.

    The VAE learns a probabilistic latent representation of normal data.
    Anomalies are detected based on reconstruction error and KL divergence.
    """

    def __init__(self, input_shape: Tuple[int, int], config: dict):
        """
        Initialize VAE.

        Args:
            input_shape: (window_size, n_features)
            config: Model configuration dictionary
        """
        super(VAE, self).__init__(input_shape, config)

        vae_config = config["model"]["vae"]
        self.latent_dim = vae_config["latent_dim"]
        self.hidden_dims = vae_config["hidden_dims"]
        self.activation = vae_config["activation"]
        self.dropout = vae_config["dropout"]
        self.beta = vae_config["beta"]  # KL divergence weight
        self.use_batch_norm = vae_config.get("batch_norm", False)

        self.input_dim = self.window_size * self.n_features

        self.encoder = self._build_encoder()

        self.fc_mu = nn.Linear(self.hidden_dims[-1], self.latent_dim)
        self.fc_logvar = nn.Linear(self.hidden_dims[-1], self.latent_dim)

        self.decoder = self._build_decoder()

        self.fc_out = nn.Linear(self.hidden_dims[0], self.input_dim)

        self.print_model_info()

    def _build_encoder(self) -> nn.Module:
        """Build encoder network."""
        layers = []
        prev_dim = self.input_dim

        for hidden_dim in self.hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if self.use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(self._get_activation())
            if self.dropout > 0:
                layers.append(nn.Dropout(self.dropout))
            prev_dim = hidden_dim

        return nn.Sequential(*layers)

    def _build_decoder(self) -> nn.Module:
        """Build decoder network."""
        layers = []
        prev_dim = self.latent_dim

        decoder_dims = list(reversed(self.hidden_dims))

        for hidden_dim in decoder_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if self.use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(self._get_activation())
            if self.dropout > 0:
                layers.append(nn.Dropout(self.dropout))
            prev_dim = hidden_dim

        return nn.Sequential(*layers)

    def _get_activation(self) -> nn.Module:
        """Get activation function."""
        activations = {
            "relu": nn.ReLU(),
            "leaky_relu": nn.LeakyReLU(0.2),
            "tanh": nn.Tanh(),
            "sigmoid": nn.Sigmoid(),
        }
        return activations.get(self.activation, nn.ReLU())

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode input to latent space parameters.

        Args:
            x: Input tensor (batch_size, window_size, n_features)

        Returns:
            Tuple of (mu, logvar)
        """
        x_flat = x.view(x.size(0), -1)

        h = self.encoder(x_flat)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)

        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick: z = mu + std * epsilon

        Args:
            mu: Mean of latent distribution
            logvar: Log variance of latent distribution

        Returns:
            Sampled latent vector
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latent vector to reconstruction.

        Args:
            z: Latent vector (batch_size, latent_dim)

        Returns:
            Reconstructed output (batch_size, window_size, n_features)
        """
        h = self.decoder(z)
        x_recon_flat = self.fc_out(h)

        x_recon = x_recon_flat.view(-1, self.window_size, self.n_features)

        return x_recon

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through VAE.

        Args:
            x: Input tensor (batch_size, window_size, n_features)

        Returns:
            Tuple of (x_recon, mu, logvar)
        """
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z)

        return x_recon, mu, logvar

    def compute_loss(self, x: torch.Tensor, **kwargs) -> Dict[str, torch.Tensor]:
        """
        Compute VAE loss (reconstruction + KL divergence).

        Args:
            x: Input tensor

        Returns:
            Dictionary of losses
        """
        x_recon, mu, logvar = self.forward(x)

        recon_loss = F.mse_loss(x_recon, x, reduction="mean")

        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)

        total_loss = recon_loss + self.beta * kl_loss

        return {"total_loss": total_loss, "recon_loss": recon_loss, "kl_loss": kl_loss}

    def compute_anomaly_score(self, x: torch.Tensor) -> np.ndarray:
        """
        Compute anomaly scores based on reconstruction error and KL divergence.

        Args:
            x: Input tensor (batch_size, window_size, n_features)

        Returns:
            Array of anomaly scores
        """
        self.eval()
        with torch.no_grad():
            x_recon, mu, logvar = self.forward(x)

            recon_error = torch.mean((x - x_recon) ** 2, dim=(1, 2))

            kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)

            anomaly_scores = recon_error + self.beta * kl_div

        return anomaly_scores.cpu().numpy()

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """
        Reconstruct input data.

        Args:
            x: Input tensor

        Returns:
            Reconstructed tensor
        """
        self.eval()
        with torch.no_grad():
            x_recon, _, _ = self.forward(x)
        return x_recon

    def sample(self, num_samples: int, device: str = "cuda") -> torch.Tensor:
        """
        Sample from the learned latent distribution.

        Args:
            num_samples: Number of samples to generate
            device: Device to generate samples on

        Returns:
            Generated samples
        """
        self.eval()
        with torch.no_grad():
            z = torch.randn(num_samples, self.latent_dim).to(device)

            samples = self.decode(z)

        return samples


def create_vae(input_shape: Tuple[int, int], config: dict) -> VAE:
    """
    Factory function to create VAE model.

    Args:
        input_shape: (window_size, n_features)
        config: Configuration dictionary

    Returns:
        VAE model
    """
    model = VAE(input_shape, config)
    return model


if __name__ == "__main__":
    import yaml

    with open("../config.yaml", "r") as f:
        config = yaml.safe_load(f)

    input_shape = (100, 25)
    model = create_vae(input_shape, config)

    batch_size = 32
    x = torch.randn(batch_size, *input_shape)

    x_recon, mu, logvar = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Reconstruction shape: {x_recon.shape}")
    print(f"Mu shape: {mu.shape}")
    print(f"Logvar shape: {logvar.shape}")

    losses = model.compute_loss(x)
    print(f"\nLosses:")
    for name, value in losses.items():
        print(f"  {name}: {value.item():.4f}")

    scores = model.compute_anomaly_score(x)
    print(f"\nAnomaly scores shape: {scores.shape}")
    print(f"Score range: [{scores.min():.4f}, {scores.max():.4f}]")
