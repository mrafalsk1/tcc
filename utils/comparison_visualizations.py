import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 100
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.size"] = 11
plt.rcParams["font.family"] = "serif"
plt.rcParams["axes.labelsize"] = 12
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["xtick.labelsize"] = 10
plt.rcParams["ytick.labelsize"] = 10
plt.rcParams["legend.fontsize"] = 10
plt.rcParams["figure.titlesize"] = 16


class ComparisonVisualizer:
    """
    Creates publication-quality comparative visualizations.
    """

    COLORS = {
        "vae": "#2E86AB",  # Blue
        "ganomaly": "#A23B72",  # Purple
        "baseline": "#F18F01",  # Orange
        "normal": "#06A77D",  # Green
        "anomaly": "#D84654",  # Red
    }

    def __init__(
        self,
        output_dir: str = "results/figures",
        export_pdf: bool = True,
        export_png: bool = True,
    ):
        """
        Initialize visualizer.

        Args:
            output_dir: Directory to save figures
            export_pdf: Whether to export PDF (vector graphics)
            export_png: Whether to export PNG (high-res raster)
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.export_pdf = export_pdf
        self.export_png = export_png

    def _save_figure(self, fig, filename: str):
        """Save figure in configured formats."""
        base_path = self.output_dir / filename

        if self.export_pdf:
            pdf_path = base_path.with_suffix(".pdf")
            fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
            print(f"  Saved: {pdf_path}")

        if self.export_png:
            png_path = base_path.with_suffix(".png")
            fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
            print(f"  Saved: {png_path}")

        plt.close(fig)

    def plot_roc_comparison(
        self,
        model_results: Dict[str, Dict],
        title: str = "Comparação de Curvas ROC",
        filename: str = "roc_comparison",
    ):
        """
        Plot side-by-side ROC curves for multiple models.

        Args:
            model_results: Dictionary mapping model_name -> {'fpr': array, 'tpr': array, 'auc': float}
            title: Plot title
            filename: Output filename (without extension)
        """
        fig, ax = plt.subplots(figsize=(8, 6))

        ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Aleatório")

        for model_name, data in sorted(model_results.items()):
            color = self.COLORS.get(model_name.lower(), "#333333")
            ax.plot(
                data["fpr"],
                data["tpr"],
                linewidth=2.5,
                color=color,
                label=f'{model_name.upper()} (AUC = {data["auc"]:.4f})',
            )

        ax.set_xlabel("Taxa de Falsos Positivos", fontweight="bold")
        ax.set_ylabel("Taxa de Verdadeiros Positivos", fontweight="bold")
        ax.set_title(title, fontweight="bold", pad=15)
        ax.legend(loc="lower right", framealpha=0.9)
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])

        plt.tight_layout()
        self._save_figure(fig, filename)

    def plot_pr_comparison(
        self,
        model_results: Dict[str, Dict],
        title: str = "Comparação de Curvas Precisão-Recall",
        filename: str = "pr_comparison",
    ):
        """
        Plot side-by-side PR curves for multiple models.

        Args:
            model_results: Dictionary mapping model_name -> {'precision': array, 'recall': array, 'ap': float}
            title: Plot title
            filename: Output filename
        """
        fig, ax = plt.subplots(figsize=(8, 6))

        for model_name, data in sorted(model_results.items()):
            color = self.COLORS.get(model_name.lower(), "#333333")
            ax.plot(
                data["recall"],
                data["precision"],
                linewidth=2.5,
                color=color,
                label=f'{model_name.upper()} (AP = {data["ap"]:.4f})',
            )

        ax.set_xlabel("Recall (Revocação)", fontweight="bold")
        ax.set_ylabel("Precision (Precisão)", fontweight="bold")
        ax.set_title(title, fontweight="bold", pad=15)
        ax.legend(loc="best", framealpha=0.9)
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])

        plt.tight_layout()
        self._save_figure(fig, filename)

    def plot_metrics_comparison(
        self,
        model_stats: Dict[str, Dict],
        metrics: List[str] = None,
        title: str = "Model Performance Comparison",
        filename: str = "metrics_comparison",
    ):
        """
        Create bar chart comparing multiple metrics across models.

        Args:
            model_stats: Dictionary mapping model_name -> {'metric_name': {'mean': float, 'std': float}}
            metrics: List of metrics to plot (default: ['roc_auc', 'pr_auc', 'f1', 'precision', 'recall'])
            title: Plot title
            filename: Output filename
        """
        if metrics is None:
            metrics = ["roc_auc", "pr_auc", "f1", "precision", "recall"]

        models = list(model_stats.keys())
        n_models = len(models)
        n_metrics = len(metrics)

        fig, axes = plt.subplots(1, n_metrics, figsize=(4 * n_metrics, 5))
        if n_metrics == 1:
            axes = [axes]

        for idx, metric in enumerate(metrics):
            ax = axes[idx]

            means = [
                model_stats[model].get(metric, {}).get("mean", 0) for model in models
            ]
            stds = [
                model_stats[model].get(metric, {}).get("std", 0) for model in models
            ]
            colors = [self.COLORS.get(model.lower(), "#333333") for model in models]

            x = np.arange(n_models)
            bars = ax.bar(
                x,
                means,
                yerr=stds,
                capsize=5,
                color=colors,
                alpha=0.8,
                edgecolor="black",
                linewidth=1.2,
            )

            for i, (bar, mean, std) in enumerate(zip(bars, means, stds)):
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height + std,
                    f"{mean:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                )

            ax.set_ylabel("Score", fontweight="bold")
            ax.set_title(metric.upper().replace("_", "-"), fontweight="bold")
            ax.set_xticks(x)
            ax.set_xticklabels([m.upper() for m in models], rotation=0)
            ax.set_ylim([0, 1.1])
            ax.grid(True, alpha=0.3, axis="y", linestyle="--")

        fig.suptitle(title, fontweight="bold", fontsize=16, y=1.02)
        plt.tight_layout()
        self._save_figure(fig, filename)

    def plot_training_comparison(
        self,
        training_histories: Dict[str, Dict],
        title: str = "Training Convergence Comparison",
        filename: str = "training_comparison",
    ):
        """
        Compare training histories of multiple models.

        Args:
            training_histories: Dictionary mapping model_name -> {'train_loss': list, 'val_loss': list}
            title: Plot title
            filename: Output filename
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        for model_name, history in sorted(training_histories.items()):
            color = self.COLORS.get(model_name.lower(), "#333333")
            if "train_loss" in history:
                epochs = range(1, len(history["train_loss"]) + 1)
                ax1.plot(
                    epochs,
                    history["train_loss"],
                    linewidth=2,
                    color=color,
                    label=model_name.upper(),
                )

        ax1.set_xlabel("Epoch", fontweight="bold")
        ax1.set_ylabel("Training Loss", fontweight="bold")
        ax1.set_title("Training Loss", fontweight="bold")
        ax1.legend(framealpha=0.9)
        ax1.grid(True, alpha=0.3, linestyle="--")

        for model_name, history in sorted(training_histories.items()):
            color = self.COLORS.get(model_name.lower(), "#333333")
            if "val_loss" in history:
                epochs = range(1, len(history["val_loss"]) + 1)
                ax2.plot(
                    epochs,
                    history["val_loss"],
                    linewidth=2,
                    color=color,
                    label=model_name.upper(),
                )

        ax2.set_xlabel("Epoch", fontweight="bold")
        ax2.set_ylabel("Validation Loss", fontweight="bold")
        ax2.set_title("Validation Loss", fontweight="bold")
        ax2.legend(framealpha=0.9)
        ax2.grid(True, alpha=0.3, linestyle="--")

        fig.suptitle(title, fontweight="bold", fontsize=16, y=1.00)
        plt.tight_layout()
        self._save_figure(fig, filename)

    def plot_speedup_analysis(
        self,
        benchmark_results: Dict[str, Dict],
        title: str = "GPU Acceleration Analysis",
        filename: str = "speedup_analysis",
    ):
        """
        Visualize CPU vs GPU performance.

        Args:
            benchmark_results: Dictionary mapping model_name -> {'cpu_time': float, 'gpu_time': float}
            title: Plot title
            filename: Output filename
        """
        models = list(benchmark_results.keys())
        n_models = len(models)

        cpu_times = [benchmark_results[m]["cpu_time"] for m in models]
        gpu_times = [benchmark_results[m]["gpu_time"] for m in models]
        speedups = [cpu / gpu for cpu, gpu in zip(cpu_times, gpu_times)]

        fig = plt.figure(figsize=(14, 5))
        gs = GridSpec(1, 2, figure=fig)

        ax1 = fig.add_subplot(gs[0, 0])
        x = np.arange(n_models)
        width = 0.35

        bars1 = ax1.bar(
            x - width / 2,
            cpu_times,
            width,
            label="CPU",
            color="#87CEEB",
            edgecolor="black",
            linewidth=1.2,
        )
        bars2 = ax1.bar(
            x + width / 2,
            gpu_times,
            width,
            label="GPU",
            color="#98D8C8",
            edgecolor="black",
            linewidth=1.2,
        )

        ax1.set_xlabel("Model", fontweight="bold")
        ax1.set_ylabel("Execution Time (seconds)", fontweight="bold")
        ax1.set_title("CPU vs GPU Execution Time", fontweight="bold")
        ax1.set_xticks(x)
        ax1.set_xticklabels([m.upper() for m in models])
        ax1.legend(framealpha=0.9)
        ax1.grid(True, alpha=0.3, axis="y", linestyle="--")

        ax2 = fig.add_subplot(gs[0, 1])
        colors = [self.COLORS.get(m.lower(), "#333333") for m in models]
        bars = ax2.bar(
            x, speedups, color=colors, alpha=0.8, edgecolor="black", linewidth=1.2
        )
        ax2.axhline(y=1, color="red", linestyle="--", linewidth=2, label="No speedup")

        for i, (bar, speedup) in enumerate(zip(bars, speedups)):
            height = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f"{speedup:.1f}x",
                ha="center",
                va="bottom",
                fontsize=11,
                fontweight="bold",
            )

        ax2.set_xlabel("Model", fontweight="bold")
        ax2.set_ylabel("Speedup (CPU time / GPU time)", fontweight="bold")
        ax2.set_title("GPU Speedup Factor", fontweight="bold")
        ax2.set_xticks(x)
        ax2.set_xticklabels([m.upper() for m in models])
        ax2.legend(framealpha=0.9)
        ax2.grid(True, alpha=0.3, axis="y", linestyle="--")

        fig.suptitle(title, fontweight="bold", fontsize=16, y=1.00)
        plt.tight_layout()
        self._save_figure(fig, filename)

    def plot_confusion_matrices(
        self,
        confusion_matrices: Dict[str, np.ndarray],
        title: str = "Comparação de Matrizes de Confusão",
        filename: str = "confusion_matrices",
    ):
        """
        Plot confusion matrices for multiple models side by side.

        Args:
            confusion_matrices: Dictionary mapping model_name -> confusion_matrix [[TN, FP], [FN, TP]]
            title: Plot title
            filename: Output filename
        """
        n_models = len(confusion_matrices)
        fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5))

        if n_models == 1:
            axes = [axes]

        for ax, (model_name, cm) in zip(axes, sorted(confusion_matrices.items())):
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                cbar=True,
                xticklabels=["Normal", "Anomalia"],
                yticklabels=["Normal", "Anomalia"],
                annot_kws={"size": 14, "weight": "bold"},
                ax=ax,
                square=True,
            )

            ax.set_xlabel("Rótulo Predito", fontweight="bold")
            ax.set_ylabel("Rótulo Verdadeiro", fontweight="bold")
            ax.set_title(f"{model_name.upper()}", fontweight="bold", pad=10)

        fig.suptitle(title, fontweight="bold", fontsize=16, y=1.00)
        plt.tight_layout()
        self._save_figure(fig, filename)

    def plot_anomaly_score_distributions(
        self,
        model_scores: Dict[str, Tuple[np.ndarray, np.ndarray]],
        title: str = "Distribuição de Scores de Anomalia",
        filename: str = "score_distributions",
    ):
        """
        Plot anomaly score distributions for normal vs anomalous samples.

        Args:
            model_scores: Dictionary mapping model_name -> (normal_scores, anomaly_scores)
            title: Plot title
            filename: Output filename
        """
        n_models = len(model_scores)
        fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5))

        if n_models == 1:
            axes = [axes]

        for ax, (model_name, (normal_scores, anomaly_scores)) in zip(
            axes, sorted(model_scores.items())
        ):
            ax.hist(
                normal_scores,
                bins=50,
                alpha=0.6,
                color=self.COLORS["normal"],
                label="Normal",
                density=True,
            )
            ax.hist(
                anomaly_scores,
                bins=50,
                alpha=0.6,
                color=self.COLORS["anomaly"],
                label="Anomalia",
                density=True,
            )

            ax.set_xlabel("Score de Anomalia", fontweight="bold")
            ax.set_ylabel("Densidade", fontweight="bold")
            ax.set_title(f"{model_name.upper()}", fontweight="bold", pad=10)
            ax.legend(framealpha=0.9)
            ax.grid(True, alpha=0.3, axis="y", linestyle="--")

        fig.suptitle(title, fontweight="bold", fontsize=16, y=1.00)
        plt.tight_layout()
        self._save_figure(fig, filename)


def create_comparison_plots(results_dir: str, output_dir: str = "results/figures"):
    """
    Auto-generate all comparison plots from results directory.

    Args:
        results_dir: Directory containing model results
        output_dir: Output directory for figures
    """
    viz = ComparisonVisualizer(output_dir)
    results_path = Path(results_dir)

    print(f"\nGenerating comparison visualizations...")
    print(f"Results directory: {results_path}")
    print(f"Output directory: {viz.output_dir}\n")


if __name__ == "__main__":
    print("Comparison Visualization Utilities")
    print("=" * 60)
