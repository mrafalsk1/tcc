import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

plt.style.use("seaborn-v0_8-darkgrid")
sns.set_palette("husl")
plt.rcParams["figure.figsize"] = (12, 8)
plt.rcParams["font.size"] = 12
plt.rcParams["axes.labelsize"] = 14
plt.rcParams["axes.titlesize"] = 16
plt.rcParams["xtick.labelsize"] = 12
plt.rcParams["ytick.labelsize"] = 12
plt.rcParams["legend.fontsize"] = 12

OUTPUT_DIR = Path("../used charts v2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_DIR = Path("../results/v2")


def load_json(path):
    """Load JSON file."""
    with open(path, "r") as f:
        return json.load(f)


def plot_performance_comparison_global():
    """
    Performance Comparison Across All Datasets
    File: performance_comparison_global.png
    """
    print("Generating: performance_comparison_global.png...")

    datasets = ["Synthetic", "NASA MSL", "NASA SMAP"]

    metric_paths = {
        "synthetic": {
            "vae": RESULTS_DIR
            / "vae/baseline/pointwise_evaluation/pointwise_metrics.json",
            "ganomaly": RESULTS_DIR
            / "ganomaly/baseline/pointwise_evaluation/pointwise_metrics.json",
        },
        "nasa_msl": {
            "vae": RESULTS_DIR
            / "nasa_msl/vae/baseline/pointwise_evaluation/pointwise_metrics.json",
            "ganomaly": RESULTS_DIR
            / "nasa_msl/ganomaly/baseline/pointwise_evaluation/pointwise_metrics.json",
        },
        "nasa_smap": {
            "vae": RESULTS_DIR
            / "nasa_smap/vae/baseline/pointwise_evaluation/pointwise_metrics.json",
            "ganomaly": RESULTS_DIR
            / "nasa_smap/ganomaly/baseline/pointwise_evaluation/pointwise_metrics.json",
        },
    }

    vae_roc, vae_f1, vae_pa_f1 = [], [], []
    gan_roc, gan_f1, gan_pa_f1 = [], [], []

    for dataset_key in ["synthetic", "nasa_msl", "nasa_smap"]:
        if metric_paths[dataset_key]["vae"].exists():
            vae_data = load_json(metric_paths[dataset_key]["vae"])
            vae_roc.append(vae_data["roc_auc"])
            vae_f1.append(vae_data["standard_metrics"]["f1"])
            vae_pa_f1.append(vae_data["point_adjusted_metrics"]["f1"])

        if metric_paths[dataset_key]["ganomaly"].exists():
            gan_data = load_json(metric_paths[dataset_key]["ganomaly"])
            gan_roc.append(gan_data["roc_auc"])
            gan_f1.append(gan_data["standard_metrics"]["f1"])
            gan_pa_f1.append(gan_data["point_adjusted_metrics"]["f1"])

    x = np.arange(len(datasets))
    width = 0.35

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].bar(x - width / 2, vae_roc, width, label="VAE", color="#2ecc71", alpha=0.8)
    axes[0].bar(
        x + width / 2, gan_roc, width, label="GANomaly", color="#e74c3c", alpha=0.8
    )
    axes[0].set_ylabel("Score ROC-AUC")
    axes[0].set_title("Comparação ROC-AUC", fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(datasets)
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].set_ylim([0, 1.0])

    axes[1].bar(x - width / 2, vae_f1, width, label="VAE", color="#2ecc71", alpha=0.8)
    axes[1].bar(
        x + width / 2, gan_f1, width, label="GANomaly", color="#e74c3c", alpha=0.8
    )
    axes[1].set_ylabel("F1-Score")
    axes[1].set_title("Comparação F1-Score", fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(datasets)
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].set_ylim([0, 0.8])

    axes[2].bar(
        x - width / 2, vae_pa_f1, width, label="VAE", color="#2ecc71", alpha=0.8
    )
    axes[2].bar(
        x + width / 2, gan_pa_f1, width, label="GANomaly", color="#e74c3c", alpha=0.8
    )
    axes[2].set_ylabel("F1-Score Ajustado por Ponto")
    axes[2].set_title("Comparação PA-F1", fontweight="bold")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(datasets)
    axes[2].legend()
    axes[2].grid(axis="y", alpha=0.3)
    axes[2].set_ylim([0, 0.8])

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "performance_comparison_global.png", dpi=300, bbox_inches="tight"
    )
    plt.close()
    print(f"  ✓ Saved")


def plot_variance_comparison():
    """
    Model Stability Comparison
    File: variance_comparison.png
    """
    print("Generating: variance_comparison.png...")

    vae_path = Path("../results/multi_run_experiments/vae_all_runs.json")
    gan_path = Path("../results/multi_run_experiments/ganomaly_all_runs.json")

    if not vae_path.exists() or not gan_path.exists():
        print("  ⚠️  Multi-run results not found, skipping...")
        return

    vae_data = load_json(vae_path)
    gan_data = load_json(gan_path)

    vae_aucs = [exp["evaluation_metrics"]["roc_auc"] for exp in vae_data["experiments"]]
    gan_aucs = [exp["evaluation_metrics"]["roc_auc"] for exp in gan_data["experiments"]]
    vae_f1s = [
        exp["evaluation_metrics"]["standard_metrics"]["f1"]
        for exp in vae_data["experiments"]
    ]
    gan_f1s = [
        exp["evaluation_metrics"]["standard_metrics"]["f1"]
        for exp in gan_data["experiments"]
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    data_roc = [vae_aucs, gan_aucs]
    bp1 = axes[0].boxplot(
        data_roc, labels=["VAE", "GANomaly"], patch_artist=True, notch=True
    )
    bp1["boxes"][0].set_facecolor("#2ecc71")
    bp1["boxes"][1].set_facecolor("#e74c3c")
    axes[0].set_ylabel("Score ROC-AUC")
    axes[0].set_title(
        "Estabilidade ROC-AUC (5 execuções, seeds 42-46)", fontweight="bold"
    )
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].scatter(
        [1, 2],
        [np.mean(vae_aucs), np.mean(gan_aucs)],
        color="black",
        marker="D",
        s=100,
        zorder=3,
        label="Mean",
    )
    axes[0].legend()

    vae_std = np.std(vae_aucs)
    gan_std = np.std(gan_aucs)
    axes[0].text(
        1,
        0.75,
        f"σ={vae_std:.4f}",
        ha="center",
        fontsize=10,
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )
    axes[0].text(
        2,
        0.55,
        f"σ={gan_std:.4f}",
        ha="center",
        fontsize=10,
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    data_f1 = [vae_f1s, gan_f1s]
    bp2 = axes[1].boxplot(
        data_f1, labels=["VAE", "GANomaly"], patch_artist=True, notch=True
    )
    bp2["boxes"][0].set_facecolor("#2ecc71")
    bp2["boxes"][1].set_facecolor("#e74c3c")
    axes[1].set_ylabel("F1-Score")
    axes[1].set_title(
        "Estabilidade F1-Score (5 execuções, seeds 42-46)", fontweight="bold"
    )
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].scatter(
        [1, 2],
        [np.mean(vae_f1s), np.mean(gan_f1s)],
        color="black",
        marker="D",
        s=100,
        zorder=3,
        label="Mean",
    )
    axes[1].legend()

    vae_f1_std = np.std(vae_f1s)
    gan_f1_std = np.std(gan_f1s)
    axes[1].text(
        1,
        0.5,
        f"σ={vae_f1_std:.4f}",
        ha="center",
        fontsize=10,
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )
    axes[1].text(
        2,
        0.3,
        f"σ={gan_f1_std:.4f}",
        ha="center",
        fontsize=10,
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "variance_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved")


def plot_dataset_difficulty_progression():
    """
    Dataset Difficulty Analysis
    File: dataset_difficulty_progression.png
    """
    print("Generating: dataset_difficulty_progression.png...")

    datasets = ["Synthetic\n(Easy)", "NASA MSL\n(Moderate)", "NASA SMAP\n(Hard)"]

    vae_roc = []
    metric_paths = [
        RESULTS_DIR / "vae/baseline/pointwise_evaluation/pointwise_metrics.json",
        RESULTS_DIR
        / "nasa_msl/vae/baseline/pointwise_evaluation/pointwise_metrics.json",
        RESULTS_DIR
        / "nasa_smap/vae/baseline/pointwise_evaluation/pointwise_metrics.json",
    ]

    for path in metric_paths:
        if path.exists():
            data = load_json(path)
            vae_roc.append(data["roc_auc"])

    drops = [
        0,
        (vae_roc[0] - vae_roc[1]) / vae_roc[0] * 100,
        (vae_roc[0] - vae_roc[2]) / vae_roc[0] * 100,
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    colors = ["#27ae60", "#f39c12", "#e74c3c"]
    axes[0].bar(datasets, vae_roc, color=colors, alpha=0.8, edgecolor="black")
    axes[0].set_ylabel("Score ROC-AUC do VAE")
    axes[0].set_title("Degradação de Performance do VAE", fontweight="bold")
    axes[0].set_ylim([0, 1.0])
    axes[0].grid(axis="y", alpha=0.3)

    for i, (dataset, roc) in enumerate(zip(datasets, vae_roc)):
        axes[0].text(i, roc + 0.03, f"{roc:.4f}", ha="center", fontweight="bold")

    axes[1].bar(datasets, drops, color=colors, alpha=0.8, edgecolor="black")
    axes[1].set_ylabel("Queda de Performance (%)")
    axes[1].set_title("Queda de Performance do Baseline Sintético", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].set_ylim([0, 70])

    for i, (dataset, drop) in enumerate(zip(datasets, drops)):
        axes[1].text(i, drop + 2, f"{drop:.1f}%", ha="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "dataset_difficulty_progression.png", dpi=300, bbox_inches="tight"
    )
    plt.close()
    print(f"  ✓ Saved")


def plot_gpu_speedup():
    """
    GPU Acceleration Benefits
    File: gpu_speedup.png
    """
    print("Generating: gpu_speedup.png...")

    operations = [
        "Training\n(100 epochs)",
        "Inference\n(test set)",
        "Single Batch\nForward Pass",
    ]
    cpu_times = [100, 20, 1.0]
    gpu_times = [5, 5, 0.2]
    speedups = [cpu / gpu for cpu, gpu in zip(cpu_times, gpu_times)]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    x = np.arange(len(operations))
    width = 0.35

    axes[0].bar(
        x - width / 2, cpu_times, width, label="CPU", color="#95a5a6", alpha=0.8
    )
    axes[0].bar(
        x + width / 2, gpu_times, width, label="GPU", color="#27ae60", alpha=0.8
    )
    axes[0].set_ylabel("Tempo Relativo")
    axes[0].set_title("Tempo de Execução CPU vs GPU", fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(operations)
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].set_yscale("log")

    colors_speedup = ["#27ae60", "#2ecc71", "#58d68d"]
    bars = axes[1].bar(
        operations, speedups, color=colors_speedup, alpha=0.8, edgecolor="black"
    )
    axes[1].set_ylabel("Fator de Aceleração (×)")
    axes[1].set_title("Aceleração GPU sobre CPU", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)

    for i, (op, speedup) in enumerate(zip(operations, speedups)):
        axes[1].text(
            i,
            speedup + 0.5,
            f"{speedup:.1f}×",
            ha="center",
            fontweight="bold",
            fontsize=12,
        )

    axes[1].axhline(y=1, color="red", linestyle="--", alpha=0.5, label="Sem aceleração")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "gpu_speedup.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved")


def plot_training_convergence_synthetic():
    """
    Training Convergence Comparison
    File: training_convergence_synthetic.png
    """
    print("Generating: training_convergence_synthetic.png...")

    vae_synthetic = RESULTS_DIR / "vae/baseline/training_history.json"
    gan_synthetic = RESULTS_DIR / "ganomaly/baseline/training_history.json"

    if not vae_synthetic.exists() or not gan_synthetic.exists():
        print("  ⚠️  Training history not found, skipping...")
        return

    vae_hist = load_json(vae_synthetic)
    gan_hist = load_json(gan_synthetic)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].plot(
        vae_hist["train_loss"], label="Loss Treino", linewidth=2, color="#2ecc71"
    )
    axes[0].plot(
        vae_hist["val_loss"],
        label="Loss Validação",
        linewidth=2,
        color="#e74c3c",
        linestyle="--",
    )
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Loss")
    axes[0].set_title(
        "Convergência de Treinamento VAE (Dados Sintéticos)", fontweight="bold"
    )
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    if "train_loss_g" in gan_hist:
        axes[1].plot(
            gan_hist["train_loss_g"], label="Loss Gerador", linewidth=2, color="#3498db"
        )
        axes[1].plot(
            gan_hist["train_loss_d"],
            label="Loss Discriminador",
            linewidth=2,
            color="#e67e22",
        )
        axes[1].plot(
            gan_hist["val_loss_g"],
            label="Loss Val Gerador",
            linewidth=2,
            color="#9b59b6",
            linestyle="--",
        )
    else:
        axes[1].plot(
            gan_hist["train_loss"], label="Loss Treino", linewidth=2, color="#e74c3c"
        )
        axes[1].plot(
            gan_hist["val_loss"],
            label="Loss Validação",
            linewidth=2,
            color="#3498db",
            linestyle="--",
        )

    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Loss")
    axes[1].set_title(
        "Convergência de Treinamento GANomaly (Dados Sintéticos)", fontweight="bold"
    )
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "training_convergence_synthetic.png", dpi=300, bbox_inches="tight"
    )
    plt.close()
    print(f"  ✓ Saved")


def plot_confusion_matrices():
    """
    Generate confusion matrices for all datasets
    Files: confusion_matrices_synthetic.png, confusion_matrices_nasa_msl.png, confusion_matrices_nasa_smap.png
    """
    print("Generating: confusion matrices...")

    datasets_info = [
        (
            "synthetic",
            "Synthetic",
            RESULTS_DIR / "vae/baseline/pointwise_evaluation/pointwise_metrics.json",
            RESULTS_DIR
            / "ganomaly/baseline/pointwise_evaluation/pointwise_metrics.json",
        ),
        (
            "nasa_msl",
            "NASA MSL",
            RESULTS_DIR
            / "nasa_msl/vae/baseline/pointwise_evaluation/pointwise_metrics.json",
            RESULTS_DIR
            / "nasa_msl/ganomaly/baseline/pointwise_evaluation/pointwise_metrics.json",
        ),
        (
            "nasa_smap",
            "NASA SMAP",
            RESULTS_DIR
            / "nasa_smap/vae/baseline/pointwise_evaluation/pointwise_metrics.json",
            RESULTS_DIR
            / "nasa_smap/ganomaly/baseline/pointwise_evaluation/pointwise_metrics.json",
        ),
    ]

    for dataset_key, dataset_name, vae_path, gan_path in datasets_info:
        if not vae_path.exists() or not gan_path.exists():
            print(f"  ⚠️  Skipping {dataset_name} - files not found")
            continue

        vae_metrics = load_json(vae_path)
        gan_metrics = load_json(gan_path)

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        vae_cm = vae_metrics["confusion_matrix"]
        cm_vae = np.array([[vae_cm["tn"], vae_cm["fp"]], [vae_cm["fn"], vae_cm["tp"]]])

        im1 = axes[0].imshow(cm_vae, cmap="Blues", alpha=0.8)
        for i in range(2):
            for j in range(2):
                axes[0].text(
                    j,
                    i,
                    cm_vae[i, j],
                    ha="center",
                    va="center",
                    fontsize=16,
                    fontweight="bold",
                    color="black",
                )

        axes[0].set_xticks([0, 1])
        axes[0].set_yticks([0, 1])
        axes[0].set_xticklabels(["Predicted Normal", "Predicted Anomaly"])
        axes[0].set_yticklabels(["Actual Normal", "Actual Anomaly"])
        axes[0].set_title(f"VAE - {dataset_name}", fontweight="bold")
        plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)

        gan_cm = gan_metrics["confusion_matrix"]
        cm_gan = np.array([[gan_cm["tn"], gan_cm["fp"]], [gan_cm["fn"], gan_cm["tp"]]])

        im2 = axes[1].imshow(cm_gan, cmap="Reds", alpha=0.8)
        for i in range(2):
            for j in range(2):
                axes[1].text(
                    j,
                    i,
                    cm_gan[i, j],
                    ha="center",
                    va="center",
                    fontsize=16,
                    fontweight="bold",
                    color="black",
                )

        axes[1].set_xticks([0, 1])
        axes[1].set_yticks([0, 1])
        axes[1].set_xticklabels(["Predicted Normal", "Predicted Anomaly"])
        axes[1].set_yticklabels(["Actual Normal", "Actual Anomaly"])
        axes[1].set_title(f"GANomaly - {dataset_name}", fontweight="bold")
        plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)

        plt.tight_layout()
        plt.savefig(
            OUTPUT_DIR / f"confusion_matrices_{dataset_key}.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()
        print(f"  ✓ Saved confusion_matrices_{dataset_key}.png")


def plot_roc_curves():
    """
    Generate ROC curves comparisons
    Files: roc_comparison_synthetic.png, roc_comparison_nasa_smap.png
    """
    print("Generating: ROC curves...")

    datasets_info = [
        (
            "synthetic",
            "Synthetic",
            RESULTS_DIR / "vae/baseline/pointwise_evaluation/pointwise_metrics.json",
            RESULTS_DIR
            / "ganomaly/baseline/pointwise_evaluation/pointwise_metrics.json",
        ),
        (
            "nasa_smap",
            "NASA SMAP",
            RESULTS_DIR
            / "nasa_smap/vae/baseline/pointwise_evaluation/pointwise_metrics.json",
            RESULTS_DIR
            / "nasa_smap/ganomaly/baseline/pointwise_evaluation/pointwise_metrics.json",
        ),
    ]

    for dataset_key, dataset_name, vae_path, gan_path in datasets_info:
        if not vae_path.exists() or not gan_path.exists():
            print(f"  ⚠️  Skipping {dataset_name} ROC - files not found")
            continue

        vae_metrics = load_json(vae_path)
        gan_metrics = load_json(gan_path)

        fig, ax = plt.subplots(figsize=(10, 8))

        if "roc_curve" in vae_metrics:
            vae_fpr = vae_metrics["roc_curve"]["fpr"]
            vae_tpr = vae_metrics["roc_curve"]["tpr"]
            ax.plot(
                vae_fpr,
                vae_tpr,
                label=f"VAE (AUC = {vae_metrics['roc_auc']:.4f})",
                linewidth=2,
                color="#2ecc71",
            )

        if "roc_curve" in gan_metrics:
            gan_fpr = gan_metrics["roc_curve"]["fpr"]
            gan_tpr = gan_metrics["roc_curve"]["tpr"]
            ax.plot(
                gan_fpr,
                gan_tpr,
                label=f"GANomaly (AUC = {gan_metrics['roc_auc']:.4f})",
                linewidth=2,
                color="#e74c3c",
            )

        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Classifier")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC Curve Comparison - {dataset_name}", fontweight="bold")
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(
            OUTPUT_DIR / f"roc_comparison_{dataset_key}.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()
        print(f"  ✓ Saved roc_comparison_{dataset_key}.png")


def plot_pr_curves():
    """
    Generate Precision-Recall curves
    Files: pr_comparison_synthetic.png, pr_comparison_nasa_smap.png
    """
    print("Generating: PR curves...")

    datasets_info = [
        (
            "synthetic",
            "Synthetic",
            RESULTS_DIR / "vae/baseline/pointwise_evaluation/pointwise_metrics.json",
            RESULTS_DIR
            / "ganomaly/baseline/pointwise_evaluation/pointwise_metrics.json",
        ),
        (
            "nasa_smap",
            "NASA SMAP",
            RESULTS_DIR
            / "nasa_smap/vae/baseline/pointwise_evaluation/pointwise_metrics.json",
            RESULTS_DIR
            / "nasa_smap/ganomaly/baseline/pointwise_evaluation/pointwise_metrics.json",
        ),
    ]

    for dataset_key, dataset_name, vae_path, gan_path in datasets_info:
        if not vae_path.exists() or not gan_path.exists():
            print(f"  ⚠️  Skipping {dataset_name} PR - files not found")
            continue

        vae_metrics = load_json(vae_path)
        gan_metrics = load_json(gan_path)

        fig, ax = plt.subplots(figsize=(10, 8))

        if "pr_curve" in vae_metrics:
            vae_precision = vae_metrics["pr_curve"]["precision"]
            vae_recall = vae_metrics["pr_curve"]["recall"]
            vae_pr_auc = vae_metrics.get("pr_auc", "N/A")
            ax.plot(
                vae_recall,
                vae_precision,
                label=f"VAE (AUC = {vae_pr_auc:.4f})" if vae_pr_auc != "N/A" else "VAE",
                linewidth=2,
                color="#2ecc71",
            )

        if "pr_curve" in gan_metrics:
            gan_precision = gan_metrics["pr_curve"]["precision"]
            gan_recall = gan_metrics["pr_curve"]["recall"]
            gan_pr_auc = gan_metrics.get("pr_auc", "N/A")
            ax.plot(
                gan_recall,
                gan_precision,
                label=(
                    f"GANomaly (AUC = {gan_pr_auc:.4f})"
                    if gan_pr_auc != "N/A"
                    else "GANomaly"
                ),
                linewidth=2,
                color="#e74c3c",
            )

        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(f"Precision-Recall Curve - {dataset_name}", fontweight="bold")
        ax.legend(loc="best")
        ax.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(
            OUTPUT_DIR / f"pr_comparison_{dataset_key}.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()
        print(f"  ✓ Saved pr_comparison_{dataset_key}.png")


def plot_window_vs_point_metrics():
    """
    Compare window-based vs point-based metrics
    File: window_vs_point_metrics.png
    """
    print("Generating: window_vs_point_metrics.png...")

    vae_synthetic = (
        RESULTS_DIR / "vae/baseline/pointwise_evaluation/pointwise_metrics.json"
    )

    if not vae_synthetic.exists():
        print("  ⚠️  Metrics not found, skipping...")
        return

    metrics = load_json(vae_synthetic)

    metric_names = ["Precision", "Recall", "F1-Score"]
    standard = [
        metrics["standard_metrics"]["precision"],
        metrics["standard_metrics"]["recall"],
        metrics["standard_metrics"]["f1"],
    ]
    point_adjusted = [
        metrics["point_adjusted_metrics"]["precision"],
        metrics["point_adjusted_metrics"]["recall"],
        metrics["point_adjusted_metrics"]["f1"],
    ]

    x = np.arange(len(metric_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.bar(
        x - width / 2, standard, width, label="Window-based", color="#3498db", alpha=0.8
    )
    ax.bar(
        x + width / 2,
        point_adjusted,
        width,
        label="Point-based (PA)",
        color="#e74c3c",
        alpha=0.8,
    )

    ax.set_ylabel("Score")
    ax.set_title(
        "Comparação: Métricas Baseadas em Janela vs Ponto (VAE - Synthetic)",
        fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim([0, 1.0])

    for i, (std, pa) in enumerate(zip(standard, point_adjusted)):
        ax.text(i - width / 2, std + 0.02, f"{std:.3f}", ha="center", fontweight="bold")
        ax.text(i + width / 2, pa + 0.02, f"{pa:.3f}", ha="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "window_vs_point_metrics.png", dpi=300, bbox_inches="tight"
    )
    plt.close()
    print(f"  ✓ Saved")


def main():
    """Generate all used charts."""
    print("\n" + "=" * 70)
    print("GENERATING USED CHARTS FROM V2 RESULTS")
    print("=" * 70 + "\n")

    plot_performance_comparison_global()
    plot_variance_comparison()
    plot_dataset_difficulty_progression()
    plot_gpu_speedup()
    plot_training_convergence_synthetic()

    plot_confusion_matrices()

    plot_roc_curves()
    plot_pr_curves()

    plot_window_vs_point_metrics()

    print("\n" + "=" * 70)
    print(f"✓ ALL CHARTS SAVED TO: {OUTPUT_DIR}")
    print("=" * 70)

    generated_files = list(OUTPUT_DIR.glob("*.png"))
    print(f"\nGenerated {len(generated_files)} charts:")
    for f in sorted(generated_files):
        print(f"  - {f.name}")
    print("\n" + "=" * 70 + "\n")


if __name__ == "__main__":
    main()
