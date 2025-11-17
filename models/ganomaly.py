import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple
from models.base import BaseAnomalyDetector


class Generator(nn.Module):
    """
    Generator network with encoder-decoder architecture.

    Encoder: x -> z
    Decoder: z -> x_hat
    """

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        n_features: int,
        activation: str = "leaky_relu",
        dropout: float = 0.0,
    ):
        """
        Initialize generator.

        Args:
            input_dim: Input dimension (flattened)
            latent_dim: Latent dimension
            n_features: Number of feature channels
            activation: Activation function
            dropout: Dropout probability
        """
        super(Generator, self).__init__()

        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.n_features = n_features

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, n_features * 4),
            self._get_activation(activation),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(n_features * 4, n_features * 2),
            self._get_activation(activation),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(n_features * 2, n_features),
            self._get_activation(activation),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(n_features, latent_dim),
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, n_features),
            self._get_activation(activation),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(n_features, n_features * 2),
            self._get_activation(activation),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(n_features * 2, n_features * 4),
            self._get_activation(activation),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(n_features * 4, input_dim),
            nn.Tanh(),
        )

    def _get_activation(self, name: str) -> nn.Module:
        """Get activation function."""
        activations = {
            "relu": nn.ReLU(),
            "leaky_relu": nn.LeakyReLU(0.2),
            "tanh": nn.Tanh(),
            "sigmoid": nn.Sigmoid(),
        }
        return activations.get(name, nn.LeakyReLU(0.2))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through generator.

        Args:
            x: Input tensor (batch_size, input_dim)

        Returns:
            Tuple of (reconstructed_x, latent_z)
        """
        z = self.encoder(x)
        x_recon = self.decoder(z)
        return x_recon, z


class Encoder(nn.Module):
    """
    Additional encoder network (E2) for latent space consistency.

    Maps reconstructed output back to latent space: x_hat -> z_hat
    """

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        n_features: int,
        activation: str = "leaky_relu",
        dropout: float = 0.0,
    ):
        """
        Initialize encoder.

        Args:
            input_dim: Input dimension (flattened)
            latent_dim: Latent dimension
            n_features: Number of feature channels
            activation: Activation function
            dropout: Dropout probability
        """
        super(Encoder, self).__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, n_features * 4),
            self._get_activation(activation),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(n_features * 4, n_features * 2),
            self._get_activation(activation),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(n_features * 2, n_features),
            self._get_activation(activation),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(n_features, latent_dim),
        )

    def _get_activation(self, name: str) -> nn.Module:
        """Get activation function."""
        activations = {
            "relu": nn.ReLU(),
            "leaky_relu": nn.LeakyReLU(0.2),
            "tanh": nn.Tanh(),
            "sigmoid": nn.Sigmoid(),
        }
        return activations.get(name, nn.LeakyReLU(0.2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through encoder.

        Args:
            x: Input tensor (batch_size, input_dim)

        Returns:
            Latent representation (batch_size, latent_dim)
        """
        z = self.encoder(x)
        return z


class Discriminator(nn.Module):
    """
    Discriminator network for adversarial training.

    Distinguishes between real and generated (reconstructed) samples.
    """

    def __init__(
        self,
        input_dim: int,
        n_features: int,
        activation: str = "leaky_relu",
        dropout: float = 0.0,
    ):
        """
        Initialize discriminator.

        Args:
            input_dim: Input dimension (flattened)
            n_features: Number of feature channels
            activation: Activation function
            dropout: Dropout probability
        """
        super(Discriminator, self).__init__()

        self.discriminator = nn.Sequential(
            nn.Linear(input_dim, n_features * 4),
            self._get_activation(activation),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(n_features * 4, n_features * 2),
            self._get_activation(activation),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(n_features * 2, n_features),
            self._get_activation(activation),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(n_features, 1),
            nn.Sigmoid(),
        )

    def _get_activation(self, name: str) -> nn.Module:
        """Get activation function."""
        activations = {
            "relu": nn.ReLU(),
            "leaky_relu": nn.LeakyReLU(0.2),
            "tanh": nn.Tanh(),
            "sigmoid": nn.Sigmoid(),
        }
        return activations.get(name, nn.LeakyReLU(0.2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through discriminator.

        Args:
            x: Input tensor (batch_size, input_dim)

        Returns:
            Probability of being real (batch_size, 1)
        """
        prob = self.discriminator(x)
        return prob


class GANomaly(BaseAnomalyDetector):
    """
    GANomaly model for anomaly detection.

    Architecture:
    - Generator (G): Encoder-Decoder (x -> z -> x_hat)
    - Encoder (E): Maps reconstruction to latent space (x_hat -> z_hat)
    - Discriminator (D): Distinguishes real from reconstructed

    Anomaly Score: ||z - z_hat||_1 (latent space distance)
    """

    def __init__(self, input_shape: Tuple[int, int], config: dict):
        """
        Initialize GANomaly.

        Args:
            input_shape: (window_size, n_features)
            config: Model configuration dictionary
        """
        super(GANomaly, self).__init__(input_shape, config)

        ganomaly_config = config["model"]["ganomaly"]
        self.latent_dim = ganomaly_config["latent_dim"]
        self.hidden_features = ganomaly_config["n_features"]  # Hidden layer size
        self.activation = ganomaly_config["activation"]
        self.dropout = ganomaly_config["dropout"]

        self.w_adv = ganomaly_config["w_adv"]
        self.w_con = ganomaly_config["w_con"]
        self.w_enc = ganomaly_config["w_enc"]

        self.input_dim = self.window_size * self.n_features

        self.generator = Generator(
            self.input_dim,
            self.latent_dim,
            self.hidden_features,
            self.activation,
            self.dropout,
        )

        self.encoder = Encoder(
            self.input_dim,
            self.latent_dim,
            self.hidden_features,
            self.activation,
            self.dropout,
        )

        self.discriminator = Discriminator(
            self.input_dim, self.hidden_features, self.activation, self.dropout
        )

        self.print_model_info()

    def forward(self, x: torch.Tensor) -> Tuple:
        """
        Forward pass through GANomaly.

        Args:
            x: Input tensor (batch_size, window_size, n_features)

        Returns:
            Tuple of (x_recon, z, z_hat)
        """
        x_flat = x.view(x.size(0), -1)

        x_recon_flat, z = self.generator(x_flat)

        z_hat = self.encoder(x_recon_flat)

        x_recon = x_recon_flat.view(x.size(0), self.window_size, self.n_features)

        return x_recon, z, z_hat

    def compute_loss(
        self, x: torch.Tensor, train_generator: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Compute GANomaly losses.

        Args:
            x: Input tensor
            train_generator: If True, compute generator loss; else discriminator loss

        Returns:
            Dictionary of losses
        """
        x_flat = x.view(x.size(0), -1)

        x_recon, z, z_hat = self.forward(x)
        x_recon_flat = x_recon.view(x.size(0), -1)

        if train_generator:

            pred_fake = self.discriminator(x_recon_flat)
            loss_adv = F.binary_cross_entropy(pred_fake, torch.ones_like(pred_fake))

            loss_con = F.l1_loss(x_recon, x)

            loss_enc = F.l1_loss(z_hat, z)

            loss_g = (
                self.w_adv * loss_adv + self.w_con * loss_con + self.w_enc * loss_enc
            )

            return {
                "loss_g": loss_g,
                "loss_adv": loss_adv,
                "loss_con": loss_con,
                "loss_enc": loss_enc,
            }
        else:

            pred_real = self.discriminator(x_flat)
            loss_real = F.binary_cross_entropy(pred_real, torch.ones_like(pred_real))

            pred_fake = self.discriminator(x_recon_flat.detach())
            loss_fake = F.binary_cross_entropy(pred_fake, torch.zeros_like(pred_fake))

            loss_d = (loss_real + loss_fake) / 2

            return {"loss_d": loss_d, "loss_real": loss_real, "loss_fake": loss_fake}

    def compute_anomaly_score(self, x: torch.Tensor) -> np.ndarray:
        """
        Compute anomaly scores based on latent space distance.

        Args:
            x: Input tensor (batch_size, window_size, n_features)

        Returns:
            Array of anomaly scores
        """
        self.eval()
        with torch.no_grad():
            _, z, z_hat = self.forward(x)

            anomaly_scores = torch.mean(torch.abs(z - z_hat), dim=1)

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


def create_ganomaly(input_shape: Tuple[int, int], config: dict) -> GANomaly:
    """
    Factory function to create GANomaly model.

    Args:
        input_shape: (window_size, n_features)
        config: Configuration dictionary

    Returns:
        GANomaly model
    """
    model = GANomaly(input_shape, config)
    return model


if __name__ == "__main__":
    import yaml

    with open("../config.yaml", "r") as f:
        config = yaml.safe_load(f)

    input_shape = (100, 25)
    model = create_ganomaly(input_shape, config)

    batch_size = 32
    x = torch.randn(batch_size, *input_shape)

    x_recon, z, z_hat = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Reconstruction shape: {x_recon.shape}")
    print(f"z shape: {z.shape}")
    print(f"z_hat shape: {z_hat.shape}")

    g_losses = model.compute_loss(x, train_generator=True)
    print(f"\nGenerator losses:")
    for name, value in g_losses.items():
        print(f"  {name}: {value.item():.4f}")

    d_losses = model.compute_loss(x, train_generator=False)
    print(f"\nDiscriminator losses:")
    for name, value in d_losses.items():
        print(f"  {name}: {value.item():.4f}")

    scores = model.compute_anomaly_score(x)
    print(f"\nAnomaly scores shape: {scores.shape}")
    print(f"Score range: [{scores.min():.4f}, {scores.max():.4f}]")
