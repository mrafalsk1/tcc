import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import argparse
import yaml
from pathlib import Path
import sys
import numpy as np
from tqdm import tqdm
import json

sys.path.append("..")

from models.vae import create_vae
from models.ganomaly import create_ganomaly
from data.scripts.dataset import create_dataloaders
from utils.metrics import AnomalyDetectionMetrics
from utils.visualization import plot_training_history


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    import random

    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_vae(model, train_loader, val_loader, config, device, save_dir):
    """
    Train VAE model.

    Args:
        model: VAE model
        train_loader: Training data loader
        val_loader: Validation data loader
        config: Configuration dictionary
        device: Device to train on
        save_dir: Directory to save checkpoints
    """
    print("\n" + "=" * 60)
    print("Training VAE")
    print("=" * 60)

    epochs = config["training"]["epochs"]
    lr = config["training"]["learning_rate"]

    optimizer = optim.Adam(
        model.parameters(),
        lr=lr,
        betas=config["training"]["betas"],
        weight_decay=config["training"]["weight_decay"],
    )

    if config["training"]["scheduler"] == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config["training"]["scheduler_params"]["T_max"],
            eta_min=config["training"]["scheduler_params"]["eta_min"],
        )
    else:
        scheduler = None

    writer = SummaryWriter(log_dir=save_dir / "logs")

    history = {
        "train_loss": [],
        "train_recon_loss": [],
        "train_kl_loss": [],
        "val_loss": [],
    }

    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        train_losses = []
        train_recon_losses = []
        train_kl_losses = []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch_data, _ in pbar:
            batch_data = batch_data.to(device)

            optimizer.zero_grad()
            losses = model.compute_loss(batch_data)

            losses["total_loss"].backward()
            optimizer.step()

            train_losses.append(losses["total_loss"].item())
            train_recon_losses.append(losses["recon_loss"].item())
            train_kl_losses.append(losses["kl_loss"].item())

            pbar.set_postfix(
                {
                    "loss": f"{losses['total_loss'].item():.4f}",
                    "recon": f"{losses['recon_loss'].item():.4f}",
                    "kl": f"{losses['kl_loss'].item():.4f}",
                }
            )

        model.eval()
        val_losses = []

        with torch.no_grad():
            for batch_data, _ in val_loader:
                batch_data = batch_data.to(device)
                losses = model.compute_loss(batch_data)
                val_losses.append(losses["total_loss"].item())

        train_loss = np.mean(train_losses)
        train_recon_loss = np.mean(train_recon_losses)
        train_kl_loss = np.mean(train_kl_losses)
        val_loss = np.mean(val_losses)

        history["train_loss"].append(train_loss)
        history["train_recon_loss"].append(train_recon_loss)
        history["train_kl_loss"].append(train_kl_loss)
        history["val_loss"].append(val_loss)

        print(f"\nEpoch {epoch+1}/{epochs}:")
        print(
            f"  Train Loss: {train_loss:.4f} (Recon: {train_recon_loss:.4f}, KL: {train_kl_loss:.4f})"
        )
        print(f"  Val Loss: {val_loss:.4f}")

        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Loss/train_recon", train_recon_loss, epoch)
        writer.add_scalar("Loss/train_kl", train_kl_loss, epoch)

        if scheduler:
            scheduler.step()
            writer.add_scalar("LR", scheduler.get_last_lr()[0], epoch)

        if (epoch + 1) % config["training"]["save_every"] == 0:
            checkpoint_path = save_dir / f"checkpoint_epoch_{epoch+1}.pt"
            model.save_checkpoint(checkpoint_path, epoch + 1, optimizer.state_dict())

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_path = save_dir / "best_model.pt"
            model.save_checkpoint(
                best_model_path,
                epoch + 1,
                optimizer.state_dict(),
                metrics={"val_loss": val_loss},
            )
            print(f"  → New best model saved (val_loss: {val_loss:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1

        if (
            config["training"]["early_stopping"]
            and patience_counter >= config["training"]["patience"]
        ):
            print(f"\nEarly stopping triggered after {epoch+1} epochs")
            break

    writer.close()

    with open(save_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    plot_training_history(history, save_path=save_dir / "training_history.png")

    return model, history


def train_ganomaly(model, train_loader, val_loader, config, device, save_dir):
    """
    Train GANomaly model.

    Args:
        model: GANomaly model
        train_loader: Training data loader
        val_loader: Validation data loader
        config: Configuration dictionary
        device: Device to train on
        save_dir: Directory to save checkpoints
    """
    print("\n" + "=" * 60)
    print("Training GANomaly")
    print("=" * 60)

    epochs = config["training"]["epochs"]
    lr = config["training"]["learning_rate"]

    optimizer_g = optim.Adam(
        list(model.generator.parameters()) + list(model.encoder.parameters()),
        lr=lr,
        betas=config["training"]["betas"],
        weight_decay=config["training"]["weight_decay"],
    )

    optimizer_d = optim.Adam(
        model.discriminator.parameters(),
        lr=lr,
        betas=config["training"]["betas"],
        weight_decay=config["training"]["weight_decay"],
    )

    if config["training"]["scheduler"] == "cosine":
        scheduler_g = optim.lr_scheduler.CosineAnnealingLR(
            optimizer_g,
            T_max=config["training"]["scheduler_params"]["T_max"],
            eta_min=config["training"]["scheduler_params"]["eta_min"],
        )
        scheduler_d = optim.lr_scheduler.CosineAnnealingLR(
            optimizer_d,
            T_max=config["training"]["scheduler_params"]["T_max"],
            eta_min=config["training"]["scheduler_params"]["eta_min"],
        )
    else:
        scheduler_g = None
        scheduler_d = None

    writer = SummaryWriter(log_dir=save_dir / "logs")

    history = {
        "train_loss_g": [],
        "train_loss_d": [],
        "val_loss_g": [],
    }

    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        train_losses_g = []
        train_losses_d = []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch_data, _ in pbar:
            batch_data = batch_data.to(device)

            optimizer_d.zero_grad()
            losses_d = model.compute_loss(batch_data, train_generator=False)
            losses_d["loss_d"].backward()
            optimizer_d.step()

            optimizer_g.zero_grad()
            losses_g = model.compute_loss(batch_data, train_generator=True)
            losses_g["loss_g"].backward()
            optimizer_g.step()

            train_losses_g.append(losses_g["loss_g"].item())
            train_losses_d.append(losses_d["loss_d"].item())

            pbar.set_postfix(
                {
                    "loss_g": f"{losses_g['loss_g'].item():.4f}",
                    "loss_d": f"{losses_d['loss_d'].item():.4f}",
                }
            )

        model.eval()
        val_losses_g = []

        with torch.no_grad():
            for batch_data, _ in val_loader:
                batch_data = batch_data.to(device)
                losses_g = model.compute_loss(batch_data, train_generator=True)
                val_losses_g.append(losses_g["loss_g"].item())

        train_loss_g = np.mean(train_losses_g)
        train_loss_d = np.mean(train_losses_d)
        val_loss_g = np.mean(val_losses_g)

        history["train_loss_g"].append(train_loss_g)
        history["train_loss_d"].append(train_loss_d)
        history["val_loss_g"].append(val_loss_g)

        print(f"\nEpoch {epoch+1}/{epochs}:")
        print(f"  Train Loss G: {train_loss_g:.4f}, D: {train_loss_d:.4f}")
        print(f"  Val Loss G: {val_loss_g:.4f}")

        writer.add_scalar("Loss/train_g", train_loss_g, epoch)
        writer.add_scalar("Loss/train_d", train_loss_d, epoch)
        writer.add_scalar("Loss/val_g", val_loss_g, epoch)

        if scheduler_g:
            scheduler_g.step()
            scheduler_d.step()
            writer.add_scalar("LR/generator", scheduler_g.get_last_lr()[0], epoch)
            writer.add_scalar("LR/discriminator", scheduler_d.get_last_lr()[0], epoch)

        if (epoch + 1) % config["training"]["save_every"] == 0:
            checkpoint_path = save_dir / f"checkpoint_epoch_{epoch+1}.pt"
            model.save_checkpoint(
                checkpoint_path,
                epoch + 1,
                {
                    "optimizer_g": optimizer_g.state_dict(),
                    "optimizer_d": optimizer_d.state_dict(),
                },
            )

        if val_loss_g < best_val_loss:
            best_val_loss = val_loss_g
            best_model_path = save_dir / "best_model.pt"
            model.save_checkpoint(
                best_model_path,
                epoch + 1,
                {
                    "optimizer_g": optimizer_g.state_dict(),
                    "optimizer_d": optimizer_d.state_dict(),
                },
                metrics={"val_loss_g": val_loss_g},
            )
            print(f"  → New best model saved (val_loss_g: {val_loss_g:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1

        if (
            config["training"]["early_stopping"]
            and patience_counter >= config["training"]["patience"]
        ):
            print(f"\nEarly stopping triggered after {epoch+1} epochs")
            break

    writer.close()

    with open(save_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    plot_training_history(history, save_path=save_dir / "training_history.png")

    return model, history


def main():
    parser = argparse.ArgumentParser(
        description="Train baseline anomaly detection models"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["vae", "ganomaly"],
        help="Model to train",
    )
    parser.add_argument(
        "--config", type=str, default=None, help="Path to configuration file"
    )
    parser.add_argument(
        "--data-dir", type=str, default=None, help="Path to processed data"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for checkpoints and logs",
    )
    parser.add_argument(
        "--epochs", type=int, default=None, help="Number of epochs (overrides config)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=None, help="Batch size (overrides config)"
    )
    parser.add_argument(
        "--device", type=str, default=None, help="Device to train on (overrides config)"
    )
    parser.add_argument(
        "--gpu", action="store_true", help="Use GPU (shorthand for --device cuda)"
    )
    parser.add_argument(
        "--cpu", action="store_true", help="Use CPU (shorthand for --device cpu)"
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Random seed (overrides config)"
    )

    args = parser.parse_args()

    if args.gpu:
        args.device = "cuda"
    elif args.cpu:
        args.device = "cpu"

    if args.config is None:
        if Path("config.yaml").exists():
            args.config = "config.yaml"  # Running from project root
        elif Path("../config.yaml").exists():
            args.config = "../config.yaml"  # Running from experiments/
        else:
            raise FileNotFoundError(
                "config.yaml not found. Please run from project root or experiments/ directory, "
                "or specify --config path explicitly."
            )

    if args.data_dir is None:
        if Path("data/processed").exists():
            args.data_dir = "data/processed"  # Running from project root
        elif Path("../data/processed").exists():
            args.data_dir = "../data/processed"  # Running from experiments/
        else:
            raise FileNotFoundError(
                "data/processed directory not found. Please run data preprocessing first, "
                "or specify --data-dir path explicitly."
            )

    if args.output_dir is None:
        if Path("config.yaml").exists():
            args.output_dir = "results"  # Running from project root
        else:
            args.output_dir = "../results"  # Running from experiments/

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    if args.epochs:
        config["training"]["epochs"] = args.epochs
    if args.batch_size:
        config["training"]["batch_size"] = args.batch_size
    if args.device:
        config["training"]["device"] = args.device
    if args.seed is not None:
        config["seed"] = args.seed

    set_seed(config["seed"])
    print(f"Random seed: {config['seed']}")

    device = config["training"]["device"]
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        device = "cpu"

    print(f"Using device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    output_dir = Path(args.output_dir) / args.model / "baseline"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\nLoading data...")
    train_loader, val_loader, test_loader, metadata = create_dataloaders(
        args.data_dir, config, anomaly_detection=True
    )

    input_shape = (metadata["window_size"], metadata["n_features"])
    print(f"Input shape: {input_shape}")

    print(f"\nCreating {args.model.upper()} model...")
    if args.model == "vae":
        model = create_vae(input_shape, config)
    elif args.model == "ganomaly":
        model = create_ganomaly(input_shape, config)

    model = model.to(device)

    if args.model == "vae":
        model, history = train_vae(
            model, train_loader, val_loader, config, device, output_dir
        )
    elif args.model == "ganomaly":
        model, history = train_ganomaly(
            model, train_loader, val_loader, config, device, output_dir
        )

    print("\n" + "=" * 60)
    print("Training completed!")
    print(f"Results saved to: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
