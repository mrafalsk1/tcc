import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Dict, Tuple, Optional
import numpy as np


class BaseAnomalyDetector(nn.Module, ABC):
    """
    Abstract base class for anomaly detection models.

    All anomaly detection models should inherit from this class
    and implement the required methods.
    """

    def __init__(self, input_shape: Tuple[int, int], config: dict):
        """
        Initialize base model.

        Args:
            input_shape: (window_size, n_features)
            config: Model configuration dictionary
        """
        super(BaseAnomalyDetector, self).__init__()
        self.input_shape = input_shape
        self.window_size, self.n_features = input_shape
        self.config = config

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the model.

        Args:
            x: Input tensor

        Returns:
            Model output
        """
        pass

    @abstractmethod
    def compute_loss(self, x: torch.Tensor, **kwargs) -> Dict[str, torch.Tensor]:
        """
        Compute training loss.

        Args:
            x: Input tensor
            **kwargs: Additional arguments

        Returns:
            Dictionary of losses
        """
        pass

    @abstractmethod
    def compute_anomaly_score(self, x: torch.Tensor) -> np.ndarray:
        """
        Compute anomaly scores for input samples.

        Args:
            x: Input tensor

        Returns:
            Array of anomaly scores
        """
        pass

    def get_num_parameters(self) -> int:
        """
        Get total number of parameters in the model.

        Returns:
            Number of parameters
        """
        return sum(p.numel() for p in self.parameters())

    def get_num_trainable_parameters(self) -> int:
        """
        Get number of trainable parameters in the model.

        Returns:
            Number of trainable parameters
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_model_size(self) -> float:
        """
        Get model size in MB.

        Returns:
            Model size in MB
        """
        param_size = 0
        for param in self.parameters():
            param_size += param.nelement() * param.element_size()

        buffer_size = 0
        for buffer in self.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()

        size_mb = (param_size + buffer_size) / 1024**2
        return size_mb

    def print_model_info(self):
        """Print model information."""
        print(f"\n{'='*60}")
        print(f"Model: {self.__class__.__name__}")
        print(f"{'='*60}")
        print(f"Input shape: {self.input_shape}")
        print(f"Total parameters: {self.get_num_parameters():,}")
        print(f"Trainable parameters: {self.get_num_trainable_parameters():,}")
        print(f"Model size: {self.get_model_size():.2f} MB")
        print(f"{'='*60}\n")

    def save_checkpoint(
        self,
        path: str,
        epoch: int,
        optimizer_state: Optional[dict] = None,
        metrics: Optional[dict] = None,
    ):
        """
        Save model checkpoint.

        Args:
            path: Path to save checkpoint
            epoch: Current epoch
            optimizer_state: Optimizer state dict
            metrics: Dictionary of metrics
        """
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.state_dict(),
            "model_config": self.config,
            "input_shape": self.input_shape,
        }

        if optimizer_state is not None:
            checkpoint["optimizer_state_dict"] = optimizer_state

        if metrics is not None:
            checkpoint["metrics"] = metrics

        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")

    def load_checkpoint(self, path: str, load_optimizer: bool = False) -> Tuple:
        """
        Load model checkpoint.

        Args:
            path: Path to checkpoint
            load_optimizer: Whether to load optimizer state

        Returns:
            Tuple of (epoch, optimizer_state, metrics)
        """
        checkpoint = torch.load(path, weights_only=False)
        self.load_state_dict(checkpoint["model_state_dict"])

        epoch = checkpoint.get("epoch", 0)
        optimizer_state = (
            checkpoint.get("optimizer_state_dict", None) if load_optimizer else None
        )
        metrics = checkpoint.get("metrics", None)

        print(f"Checkpoint loaded from {path} (epoch {epoch})")

        return epoch, optimizer_state, metrics


class Encoder(nn.Module):
    """
    Generic encoder network for time series.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list,
        latent_dim: int,
        activation: str = "relu",
        dropout: float = 0.0,
    ):
        """
        Initialize encoder.

        Args:
            input_dim: Input dimension (window_size * n_features)
            hidden_dims: List of hidden layer dimensions
            latent_dim: Latent dimension
            activation: Activation function name
            dropout: Dropout probability
        """
        super(Encoder, self).__init__()

        self.input_dim = input_dim
        self.latent_dim = latent_dim

        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(self._get_activation(activation))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim

        self.encoder = nn.Sequential(*layers)
        self.fc_out = nn.Linear(prev_dim, latent_dim)

    def _get_activation(self, name: str) -> nn.Module:
        """Get activation function by name."""
        activations = {
            "relu": nn.ReLU(),
            "leaky_relu": nn.LeakyReLU(0.2),
            "tanh": nn.Tanh(),
            "sigmoid": nn.Sigmoid(),
        }
        return activations.get(name, nn.ReLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor (batch_size, input_dim)

        Returns:
            Latent representation (batch_size, latent_dim)
        """
        h = self.encoder(x)
        z = self.fc_out(h)
        return z


class Decoder(nn.Module):
    """
    Generic decoder network for time series.
    """

    def __init__(
        self,
        latent_dim: int,
        hidden_dims: list,
        output_dim: int,
        activation: str = "relu",
        dropout: float = 0.0,
    ):
        """
        Initialize decoder.

        Args:
            latent_dim: Latent dimension
            hidden_dims: List of hidden layer dimensions (reversed from encoder)
            output_dim: Output dimension (window_size * n_features)
            activation: Activation function name
            dropout: Dropout probability
        """
        super(Decoder, self).__init__()

        self.latent_dim = latent_dim
        self.output_dim = output_dim

        layers = []
        prev_dim = latent_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(self._get_activation(activation))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim

        self.decoder = nn.Sequential(*layers)
        self.fc_out = nn.Linear(prev_dim, output_dim)

    def _get_activation(self, name: str) -> nn.Module:
        """Get activation function by name."""
        activations = {
            "relu": nn.ReLU(),
            "leaky_relu": nn.LeakyReLU(0.2),
            "tanh": nn.Tanh(),
            "sigmoid": nn.Sigmoid(),
        }
        return activations.get(name, nn.ReLU())

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            z: Latent representation (batch_size, latent_dim)

        Returns:
            Reconstructed output (batch_size, output_dim)
        """
        h = self.decoder(z)
        x_recon = self.fc_out(h)
        return x_recon
