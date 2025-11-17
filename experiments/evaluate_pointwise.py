import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

sys.path.append(str(Path(__file__).parent.parent))

from data.scripts.dataset import TimeSeriesDataset
from models.vae import VAE
from models.ganomaly import GANomaly


def create_vae(input_shape, config):
    """Create VAE model"""
    return VAE(input_shape, config)


def create_ganomaly(input_shape, config):
    """Create GANomaly model"""
    return GANomaly(input_shape, config)


def load_point_labels(data_dir):
    """
    Load original point-level labels from raw data.

    Args:
        data_dir: Directory containing processed data

    Returns:
        Dictionary with train/val/test point labels
    """
    metadata_path = Path(data_dir) / "metadata.yaml"
    with open(metadata_path, "r") as f:
        metadata = yaml.safe_load(f)

    labels = {}
    for split in ["train", "val", "test"]:
        label_path = Path(data_dir) / f"{split}_point_labels.npy"
        if label_path.exists():
            labels[split] = np.load(label_path)
        else:
            window_labels = np.load(Path(data_dir) / f"{split}_labels.npy")
            labels[split] = window_labels
            print(f"Warning: Using window labels for {split} (point labels not found)")

    return labels


def compute_point_anomaly_scores(model, data_loader, device, window_size):
    """
    Compute anomaly scores for each point in the time series.

    For overlapping windows, aggregate scores using mean.

    Args:
        model: Trained anomaly detection model
        data_loader: DataLoader with test data
        device: torch device
        window_size: Size of sliding windows

    Returns:
        Array of anomaly scores for each point
    """
    model.eval()

    window_scores = []
    window_indices = []

    with torch.no_grad():
        for batch_idx, (data, _) in enumerate(
            tqdm(data_loader, desc="Computing scores")
        ):
            data = data.to(device)

            scores = model.compute_anomaly_score(data)

            batch_size = data.size(0)
            start_idx = batch_idx * data_loader.batch_size

            for i in range(batch_size):
                window_scores.append(scores[i])
                window_indices.append(start_idx + i)

    n_windows = len(window_scores)
    n_points = n_windows + window_size - 1

    point_scores = np.zeros(n_points)
    point_counts = np.zeros(n_points)

    for window_idx, score in zip(window_indices, window_scores):
        start = window_idx
        end = window_idx + window_size

        point_scores[start:end] += score
        point_counts[start:end] += 1

    point_counts[point_counts == 0] = 1
    point_scores = point_scores / point_counts

    return point_scores


def compute_point_reconstruction_errors(model, data_loader, device, window_size):
    """
    Compute reconstruction error for each point.

    For VAE/GANomaly, we can compute per-point reconstruction errors
    within each window and aggregate.

    Args:
        model: Trained model
        data_loader: DataLoader
        device: torch device
        window_size: Window size

    Returns:
        Array of reconstruction errors per point
    """
    model.eval()

    all_errors = []
    all_indices = []

    with torch.no_grad():
        for batch_idx, (data, _) in enumerate(
            tqdm(data_loader, desc="Computing reconstruction")
        ):
            data = data.to(device)
            batch_size = data.size(0)

            if hasattr(model, "forward"):
                if isinstance(model, VAE):
                    recon, _, _ = model(data)
                elif isinstance(model, GANomaly):
                    recon, _, _ = model(data)
                else:
                    recon = model(data)

            errors = torch.mean((data - recon) ** 2, dim=2)
            errors = errors.cpu().numpy()

            start_idx = batch_idx * data_loader.batch_size
            for i in range(batch_size):
                all_errors.append(errors[i])
                all_indices.append(start_idx + i)

    n_windows = len(all_errors)
    n_points = n_windows + window_size - 1

    point_errors = np.zeros(n_points)
    point_counts = np.zeros(n_points)

    for window_idx, window_error in zip(all_indices, all_errors):
        start = window_idx
        end = window_idx + window_size

        point_errors[start:end] += window_error
        point_counts[start:end] += 1

    point_counts[point_counts == 0] = 1
    point_errors = point_errors / point_counts

    return point_errors


def find_optimal_threshold(scores, labels, metric="f1"):
    """
    Find optimal threshold for classification.

    Args:
        scores: Anomaly scores
        labels: True labels
        metric: Metric to optimize ('f1', 'precision', 'recall')

    Returns:
        Optimal threshold value
    """
    precision, recall, thresholds = precision_recall_curve(labels, scores)

    if metric == "f1":
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
        optimal_idx = np.argmax(f1_scores)
    elif metric == "precision":
        optimal_idx = np.argmax(precision)
    elif metric == "recall":
        optimal_idx = np.argmax(recall)
    else:
        raise ValueError(f"Unknown metric: {metric}")

    if optimal_idx < len(thresholds):
        return thresholds[optimal_idx]
    else:
        return thresholds[-1]


def compute_point_adjusted_metrics(scores, labels, threshold):
    """
    Compute point-adjusted precision and recall.

    Based on Tatbul et al. (2018): "Precision and Recall for Time Series"

    Accounts for detection delays: if an anomaly is detected within a window
    around the true anomaly, it counts as a true positive.

    Args:
        scores: Anomaly scores
        labels: True labels
        threshold: Detection threshold

    Returns:
        Dictionary with point-adjusted metrics
    """
    predictions = (scores >= threshold).astype(int)

    tp = np.sum((predictions == 1) & (labels == 1))
    fp = np.sum((predictions == 1) & (labels == 0))
    fn = np.sum((predictions == 0) & (labels == 1))
    tn = np.sum((predictions == 0) & (labels == 0))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = (
        2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    )

    window = 5

    anomaly_segments = []
    in_segment = False
    start = 0

    for i in range(len(labels)):
        if labels[i] == 1 and not in_segment:
            start = i
            in_segment = True
        elif labels[i] == 0 and in_segment:
            anomaly_segments.append((start, i - 1))
            in_segment = False

    if in_segment:
        anomaly_segments.append((start, len(labels) - 1))

    detected_segments = 0
    for start, end in anomaly_segments:
        window_start = max(0, start - window)
        window_end = min(len(predictions) - 1, end + window)

        if np.any(predictions[window_start : window_end + 1] == 1):
            detected_segments += 1

    pa_recall = (
        detected_segments / len(anomaly_segments) if len(anomaly_segments) > 0 else 0
    )

    correct_predictions = 0
    for i in range(len(predictions)):
        if predictions[i] == 1:
            window_start = max(0, i - window)
            window_end = min(len(labels) - 1, i + window)
            if np.any(labels[window_start : window_end + 1] == 1):
                correct_predictions += 1

    pa_precision = (
        correct_predictions / np.sum(predictions) if np.sum(predictions) > 0 else 0
    )
    pa_f1 = (
        2 * pa_precision * pa_recall / (pa_precision + pa_recall)
        if (pa_precision + pa_recall) > 0
        else 0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pa_precision": pa_precision,
        "pa_recall": pa_recall,
        "pa_f1": pa_f1,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def plot_point_results(scores, labels, predictions, output_dir):
    """
    Plot point-level results.

    Args:
        scores: Anomaly scores
        labels: True labels
        predictions: Predicted labels
        output_dir: Output directory
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(3, 1, figsize=(15, 10))

    axes[0].plot(scores, label="Anomaly Score", alpha=0.7)
    axes[0].set_ylabel("Anomaly Score")
    axes[0].set_title("Point-Level Anomaly Scores")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    anomaly_indices = np.where(labels == 1)[0]
    axes[1].scatter(
        anomaly_indices,
        np.ones(len(anomaly_indices)),
        c="red",
        marker="|",
        s=100,
        label="True Anomalies",
    )
    axes[1].set_ylabel("True Labels")
    axes[1].set_ylim([0.5, 1.5])
    axes[1].set_yticks([1])
    axes[1].set_yticklabels(["Anomaly"])
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    pred_indices = np.where(predictions == 1)[0]
    axes[2].scatter(
        pred_indices,
        np.ones(len(pred_indices)),
        c="blue",
        marker="|",
        s=100,
        label="Predicted Anomalies",
    )
    axes[2].set_ylabel("Predictions")
    axes[2].set_xlabel("Time Step")
    axes[2].set_ylim([0.5, 1.5])
    axes[2].set_yticks([1])
    axes[2].set_yticklabels(["Anomaly"])
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / "point_level_detection.png", dpi=300, bbox_inches="tight")
    plt.close()

    print(
        f"Saved point-level detection plot to {output_dir / 'point_level_detection.png'}"
    )


def main():
    parser = argparse.ArgumentParser(description="Point-Level Evaluation")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["vae", "ganomaly"],
        help="Model type",
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to model checkpoint"
    )
    parser.add_argument(
        "--data-dir", type=str, default=None, help="Path to processed data directory"
    )
    parser.add_argument("--config", type=str, default=None, help="Path to config file")
    parser.add_argument(
        "--batch-size", type=int, default=64, help="Batch size for evaluation"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (default: same as checkpoint dir)",
    )
    parser.add_argument("--cpu", action="store_true", help="Use CPU instead of GPU")

    args = parser.parse_args()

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

    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    if args.output_dir is None:
        args.output_dir = Path(args.checkpoint).parent / "pointwise_evaluation"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("Point-Level Evaluation")
    print("=" * 60)

    print("\nLoading data...")
    data_dir = Path(args.data_dir)

    test_data = np.load(data_dir / "test_data.npy")
    test_labels = np.load(data_dir / "test_labels.npy")
    test_dataset = TimeSeriesDataset(test_data, test_labels)

    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    print(f"Test samples: {len(test_dataset)}")

    sample_data, _ = test_dataset[0]
    input_shape = sample_data.shape
    window_size = input_shape[0]

    print(f"Input shape: {input_shape}")
    print(f"Window size: {window_size}")

    print(f"\nCreating {args.model.upper()} model...")
    if args.model == "vae":
        model = create_vae(input_shape, config)
    elif args.model == "ganomaly":
        model = create_ganomaly(input_shape, config)

    print(f"\nLoading checkpoint from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    print("Checkpoint loaded successfully!")

    print("\nComputing point-level anomaly scores...")
    point_scores = compute_point_anomaly_scores(model, test_loader, device, window_size)

    print(f"Computed scores for {len(point_scores)} points")

    test_point_labels_path = data_dir / "test_point_labels.npy"
    if test_point_labels_path.exists():
        windowed_point_labels = np.load(test_point_labels_path)
        print(f"Loaded windowed point labels: shape {windowed_point_labels.shape}")

        if windowed_point_labels.ndim == 2:
            n_windows = len(windowed_point_labels)
            n_points = n_windows + window_size - 1
            point_labels = np.zeros(n_points, dtype=int)

            for window_idx in range(n_windows):
                start = window_idx
                end = window_idx + window_size
                window_labels = windowed_point_labels[window_idx]
                for offset, label in enumerate(window_labels):
                    if label == 1:
                        point_labels[start + offset] = 1

            print(f"Aggregated to {len(point_labels)} point-level labels")
        else:
            point_labels = windowed_point_labels
            print(f"Using {len(point_labels)} point-level labels")
    else:
        print("Warning: Point-level labels not found, using window labels")
        window_labels = np.load(data_dir / "test_labels.npy")
        point_labels = np.zeros(len(point_scores))
        for i, label in enumerate(window_labels):
            start = i
            end = min(i + window_size, len(point_labels))
            if label == 1:
                point_labels[start:end] = 1

    min_len = min(len(point_scores), len(point_labels))
    point_scores = point_scores[:min_len]
    point_labels = point_labels[:min_len]

    print(f"Evaluating {min_len} points")
    print(f"Anomaly points: {np.sum(point_labels)} ({100*np.mean(point_labels):.2f}%)")

    print("\nComputing metrics...")

    if len(np.unique(point_labels)) < 2:
        print("ERROR: Test set has only one class!")
        print(f"Unique labels: {np.unique(point_labels)}")
        return

    roc_auc = roc_auc_score(point_labels, point_scores)
    pr_auc = average_precision_score(point_labels, point_scores)

    threshold = find_optimal_threshold(point_scores, point_labels, metric="f1")

    metrics = compute_point_adjusted_metrics(point_scores, point_labels, threshold)

    print("\n" + "=" * 60)
    print("Point-Level Anomaly Detection Metrics")
    print("=" * 60)
    print(f"ROC-AUC:             {roc_auc:.4f}")
    print(f"PR-AUC:              {pr_auc:.4f}")
    print(f"\nStandard Metrics:")
    print(f"Precision:           {metrics['precision']:.4f}")
    print(f"Recall:              {metrics['recall']:.4f}")
    print(f"F1-Score:            {metrics['f1']:.4f}")
    print(f"\nPoint-Adjusted Metrics (±5 steps):")
    print(f"PA-Precision:        {metrics['pa_precision']:.4f}")
    print(f"PA-Recall:           {metrics['pa_recall']:.4f}")
    print(f"PA-F1:               {metrics['pa_f1']:.4f}")
    print(f"\nThreshold:           {threshold:.4f}")
    print(f"\nConfusion Matrix:")
    print(f"  TP: {metrics['tp']:6d}  FP: {metrics['fp']:6d}")
    print(f"  FN: {metrics['fn']:6d}  TN: {metrics['tn']:6d}")
    print("=" * 60)

    results = {
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "threshold": float(threshold),
        "standard_metrics": {
            "precision": float(metrics["precision"]),
            "recall": float(metrics["recall"]),
            "f1": float(metrics["f1"]),
        },
        "point_adjusted_metrics": {
            "precision": float(metrics["pa_precision"]),
            "recall": float(metrics["pa_recall"]),
            "f1": float(metrics["pa_f1"]),
        },
        "confusion_matrix": {
            "tp": metrics["tp"],
            "fp": metrics["fp"],
            "fn": metrics["fn"],
            "tn": metrics["tn"],
        },
    }

    metrics_path = output_dir / "pointwise_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nMetrics saved to {metrics_path}")

    predictions = (point_scores >= threshold).astype(int)

    print("\nGenerating visualizations...")
    plot_point_results(point_scores, point_labels, predictions, output_dir)

    np.save(output_dir / "point_scores.npy", point_scores)
    np.save(output_dir / "point_labels.npy", point_labels)
    np.save(output_dir / "point_predictions.npy", predictions)

    print("\n" + "=" * 60)
    print("Point-level evaluation completed!")
    print(f"Results saved to: {output_dir}")
    print("=" * 60)

    print(f"\nSummary:")
    print(f"  ROC-AUC: {roc_auc:.4f}")
    print(f"  PR-AUC: {pr_auc:.4f}")
    print(f"  F1-Score: {metrics['f1']:.4f}")
    print(f"  PA-F1: {metrics['pa_f1']:.4f}")


if __name__ == "__main__":
    main()
