import sys
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix
import argparse

sys.path.append(str(Path(__file__).parent.parent))

from utils.visualization import (
    plot_roc_curve,
    plot_pr_curve,
    plot_confusion_matrix,
    plot_training_history,
)
from utils.comparison_visualizations import ComparisonVisualizer

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 100


class VisualizationGenerator:
    """Generate all visualizations from existing results."""

    def __init__(self, results_dir: str = "../results"):
        self.results_dir = Path(results_dir).resolve()

        self.combinations = [
            ("synthetic", "vae", self.results_dir / "vae/baseline"),
            ("synthetic", "ganomaly", self.results_dir / "ganomaly/baseline"),
            ("nasa_msl", "vae", self.results_dir / "nasa_msl/vae/baseline"),
            ("nasa_msl", "ganomaly", self.results_dir / "nasa_msl/ganomaly/baseline"),
            ("nasa_smap", "vae", self.results_dir / "nasa_smap/vae/baseline"),
            ("nasa_smap", "ganomaly", self.results_dir / "nasa_smap/ganomaly/baseline"),
        ]

    def load_pointwise_metrics(self, result_path: str) -> dict:
        """Load pointwise evaluation metrics from JSON."""
        metrics_file = (
            Path(result_path) / "pointwise_evaluation" / "pointwise_metrics.json"
        )

        if not metrics_file.exists():
            print(f"  ⚠️  Metrics file not found: {metrics_file}")
            return None

        with open(metrics_file, "r") as f:
            return json.load(f)

    def load_training_history(self, result_path: str) -> dict:
        """Load training history from JSON."""
        history_file = Path(result_path) / "training_history.json"

        if not history_file.exists():
            print(f"  ⚠️  Training history not found: {history_file}")
            return None

        with open(history_file, "r") as f:
            return json.load(f)

    def generate_roc_curve(self, dataset: str, model: str, result_path: str):
        """Generate ROC curve for a specific model×dataset combination."""
        print(f"  Generating ROC curve for {model.upper()} on {dataset}...")

        output_dir = Path(result_path) / "pointwise_evaluation"

        scores_file = output_dir / "point_scores.npy"
        labels_file = output_dir / "point_labels.npy"

        if not scores_file.exists() or not labels_file.exists():
            print(f"    ⚠️  NPY files not found")
            return

        scores = np.load(scores_file)
        labels = np.load(labels_file)

        from sklearn.metrics import roc_curve, auc

        fpr, tpr, _ = roc_curve(labels, scores)
        roc_auc = auc(fpr, tpr)

        plot_roc_curve(
            fpr,
            tpr,
            roc_auc,
            save_path=str(output_dir / "roc_curve.png"),
            title=f'ROC Curve - {model.upper()} on {dataset.replace("_", " ").upper()}',
        )

        print(f"    ✓ Saved ROC curve (AUC = {roc_auc:.4f})")

    def generate_pr_curve(self, dataset: str, model: str, result_path: str):
        """Generate PR curve for a specific model×dataset combination."""
        print(f"  Generating PR curve for {model.upper()} on {dataset}...")

        output_dir = Path(result_path) / "pointwise_evaluation"

        scores_file = output_dir / "point_scores.npy"
        labels_file = output_dir / "point_labels.npy"

        if not scores_file.exists() or not labels_file.exists():
            print(f"    ⚠️  NPY files not found")
            return

        scores = np.load(scores_file)
        labels = np.load(labels_file)

        from sklearn.metrics import precision_recall_curve, auc

        precision, recall, _ = precision_recall_curve(labels, scores)
        pr_auc = auc(recall, precision)

        plot_pr_curve(
            precision,
            recall,
            pr_auc,
            save_path=str(output_dir / "pr_curve.png"),
            title=f'Precision-Recall Curve - {model.upper()} on {dataset.replace("_", " ").upper()}',
        )

        print(f"    ✓ Saved PR curve (AUC = {pr_auc:.4f})")

    def generate_confusion_matrix_plot(
        self, dataset: str, model: str, result_path: str
    ):
        """Generate confusion matrix heatmap."""
        print(f"  Generating confusion matrix for {model.upper()} on {dataset}...")

        metrics = self.load_pointwise_metrics(result_path)
        if metrics is None:
            return

        if "confusion_matrix" not in metrics:
            print(f"    ⚠️  No confusion matrix data found")
            return

        cm_dict = metrics["confusion_matrix"]
        cm = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])

        output_dir = Path(result_path) / "pointwise_evaluation"
        output_dir.mkdir(parents=True, exist_ok=True)

        plot_confusion_matrix(cm, save_path=str(output_dir / "confusion_matrix.png"))

        print(f"    ✓ Saved confusion matrix")

    def generate_score_distribution(self, dataset: str, model: str, result_path: str):
        """Generate anomaly score distribution plot."""
        print(f"  Generating score distribution for {model.upper()} on {dataset}...")

        output_dir = Path(result_path) / "pointwise_evaluation"

        scores_file = output_dir / "point_scores.npy"
        labels_file = output_dir / "point_labels.npy"

        if not scores_file.exists() or not labels_file.exists():
            print(f"    ⚠️  NPY files not found")
            return

        scores = np.load(scores_file)
        labels = np.load(labels_file)

        normal_scores = scores[labels == 0]
        anomaly_scores = scores[labels == 1]

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.hist(
            normal_scores,
            bins=50,
            alpha=0.6,
            color="#06A77D",
            label=f"Amostras Normais (n={len(normal_scores):,})",
            density=True,
        )
        ax.hist(
            anomaly_scores,
            bins=50,
            alpha=0.6,
            color="#D84654",
            label=f"Amostras Anômalas (n={len(anomaly_scores):,})",
            density=True,
        )

        ax.set_xlabel("Score de Anomalia", fontsize=12, fontweight="bold")
        ax.set_ylabel("Densidade", fontsize=12, fontweight="bold")
        ax.set_title(
            f'Distribuição de Scores de Anomalia - {model.upper()} em {dataset.replace("_", " ").upper()}',
            fontsize=14,
            fontweight="bold",
        )
        ax.legend(framealpha=0.9, fontsize=10)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_dir / "score_distribution.png", dpi=300, bbox_inches="tight")
        plt.close()

        print(f"    ✓ Saved score distribution")

    def generate_threshold_analysis(self, dataset: str, model: str, result_path: str):
        """Generate threshold analysis plot (F1, Precision, Recall vs threshold)."""
        print(f"  Generating threshold analysis for {model.upper()} on {dataset}...")

        output_dir = Path(result_path) / "pointwise_evaluation"

        scores_file = output_dir / "point_scores.npy"
        labels_file = output_dir / "point_labels.npy"

        if not scores_file.exists() or not labels_file.exists():
            print(f"    ⚠️  NPY files not found")
            return

        scores = np.load(scores_file)
        labels = np.load(labels_file)

        from sklearn.metrics import precision_recall_curve, f1_score

        precision_vals, recall_vals, thresholds_pr = precision_recall_curve(
            labels, scores
        )

        f1_scores = np.zeros(len(precision_vals))
        for i in range(len(precision_vals)):
            if precision_vals[i] + recall_vals[i] > 0:
                f1_scores[i] = (
                    2
                    * (precision_vals[i] * recall_vals[i])
                    / (precision_vals[i] + recall_vals[i])
                )

        metrics = self.load_pointwise_metrics(result_path)
        best_threshold = metrics.get("threshold", 0.5) if metrics else 0.5
        best_f1 = metrics["standard_metrics"]["f1"] if metrics else 0

        fig, ax = plt.subplots(figsize=(10, 6))

        thresholds_plot = np.append(thresholds_pr, 1.0)
        ax.plot(thresholds_plot, f1_scores, "b-", linewidth=2, label="F1-Score")
        ax.plot(thresholds_plot, precision_vals, "g--", linewidth=2, label="Precision")
        ax.plot(thresholds_plot, recall_vals, "r--", linewidth=2, label="Recall")

        ax.axvline(
            x=best_threshold,
            color="purple",
            linestyle=":",
            linewidth=2,
            label=f"Best Threshold = {best_threshold:.3f}",
        )
        ax.scatter([best_threshold], [best_f1], color="purple", s=100, zorder=5)

        ax.set_xlabel("Threshold", fontsize=12, fontweight="bold")
        ax.set_ylabel("Score", fontsize=12, fontweight="bold")
        ax.set_title(
            f'Threshold Analysis - {model.upper()} on {dataset.replace("_", " ").upper()}',
            fontsize=14,
            fontweight="bold",
        )
        ax.legend(framealpha=0.9, fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])

        plt.tight_layout()
        plt.savefig(output_dir / "threshold_analysis.png", dpi=300, bbox_inches="tight")
        plt.close()

        print(f"    ✓ Saved threshold analysis")

    def regenerate_training_history_plots(
        self, dataset: str, model: str, result_path: str
    ):
        """Regenerate training history plots with fixed function."""
        print(f"  Regenerating training history for {model.upper()} on {dataset}...")

        history = self.load_training_history(result_path)
        if history is None:
            return

        output_path = Path(result_path) / "training_history.png"

        plot_training_history(history, save_path=str(output_path))
        print(f"    ✓ Regenerated training history")

    def generate_all_individual_plots(self):
        """Generate all individual plots for each model×dataset combination."""
        print("\n" + "=" * 70)
        print("GENERATING INDIVIDUAL PLOTS FOR ALL MODEL×DATASET COMBINATIONS")
        print("=" * 70)

        for dataset, model, result_path in self.combinations:
            print(f"\n📊 {model.upper()} on {dataset.upper()}")
            print("-" * 50)

            self.generate_roc_curve(dataset, model, result_path)
            self.generate_pr_curve(dataset, model, result_path)
            self.generate_confusion_matrix_plot(dataset, model, result_path)
            self.generate_score_distribution(dataset, model, result_path)
            self.generate_threshold_analysis(dataset, model, result_path)
            self.regenerate_training_history_plots(dataset, model, result_path)

    def generate_comparison_plots(self):
        """Generate comparison plots using ComparisonVisualizer."""
        print("\n" + "=" * 70)
        print("GENERATING COMPARISON PLOTS")
        print("=" * 70)

        output_dir = self.results_dir / "comparisons"
        output_dir.mkdir(parents=True, exist_ok=True)

        viz = ComparisonVisualizer(output_dir=str(output_dir))

        datasets = ["synthetic", "nasa_msl", "nasa_smap"]

        for dataset in datasets:
            print(f"\n📊 Generating comparisons for {dataset.upper()}")

            vae_path = None
            gan_path = None

            for ds, model, path in self.combinations:
                if ds == dataset:
                    if model == "vae":
                        vae_path = str(path)
                    elif model == "ganomaly":
                        gan_path = str(path)

            if vae_path is None or gan_path is None:
                print(f"  ⚠️  Missing results for {dataset}")
                continue

            vae_metrics = self.load_pointwise_metrics(vae_path)
            gan_metrics = self.load_pointwise_metrics(gan_path)

            vae_scores_file = (
                Path(vae_path) / "pointwise_evaluation" / "point_scores.npy"
            )
            vae_labels_file = (
                Path(vae_path) / "pointwise_evaluation" / "point_labels.npy"
            )
            gan_scores_file = (
                Path(gan_path) / "pointwise_evaluation" / "point_scores.npy"
            )
            gan_labels_file = (
                Path(gan_path) / "pointwise_evaluation" / "point_labels.npy"
            )

            if not all(
                [
                    vae_scores_file.exists(),
                    vae_labels_file.exists(),
                    gan_scores_file.exists(),
                    gan_labels_file.exists(),
                ]
            ):
                print(f"  ⚠️  Missing NPY files for {dataset}")
                continue

            vae_scores = np.load(vae_scores_file)
            vae_labels = np.load(vae_labels_file)
            gan_scores = np.load(gan_scores_file)
            gan_labels = np.load(gan_labels_file)

            print(f"  Creating ROC comparison...")
            from sklearn.metrics import roc_curve, auc

            vae_fpr, vae_tpr, _ = roc_curve(vae_labels, vae_scores)
            gan_fpr, gan_tpr, _ = roc_curve(gan_labels, gan_scores)

            roc_data = {
                "vae": {"fpr": vae_fpr, "tpr": vae_tpr, "auc": auc(vae_fpr, vae_tpr)},
                "ganomaly": {
                    "fpr": gan_fpr,
                    "tpr": gan_tpr,
                    "auc": auc(gan_fpr, gan_tpr),
                },
            }
            viz.plot_roc_comparison(
                roc_data,
                title=f'Comparação de Curvas ROC - {dataset.replace("_", " ").upper()}',
                filename=f"roc_comparison_{dataset}",
            )

            print(f"  Creating PR comparison...")
            from sklearn.metrics import precision_recall_curve, auc

            vae_prec, vae_rec, _ = precision_recall_curve(vae_labels, vae_scores)
            gan_prec, gan_rec, _ = precision_recall_curve(gan_labels, gan_scores)

            pr_data = {
                "vae": {
                    "precision": vae_prec,
                    "recall": vae_rec,
                    "ap": auc(vae_rec, vae_prec),
                },
                "ganomaly": {
                    "precision": gan_prec,
                    "recall": gan_rec,
                    "ap": auc(gan_rec, gan_prec),
                },
            }
            viz.plot_pr_comparison(
                pr_data,
                title=f'Comparação de Curvas Precisão-Recall - {dataset.replace("_", " ").upper()}',
                filename=f"pr_comparison_{dataset}",
            )

            if (
                vae_metrics
                and gan_metrics
                and "confusion_matrix" in vae_metrics
                and "confusion_matrix" in gan_metrics
            ):
                print(f"  Creating confusion matrix comparison...")
                vae_cm_dict = vae_metrics["confusion_matrix"]
                gan_cm_dict = gan_metrics["confusion_matrix"]
                cm_data = {
                    "vae": np.array(
                        [
                            [vae_cm_dict["tn"], vae_cm_dict["fp"]],
                            [vae_cm_dict["fn"], vae_cm_dict["tp"]],
                        ]
                    ),
                    "ganomaly": np.array(
                        [
                            [gan_cm_dict["tn"], gan_cm_dict["fp"]],
                            [gan_cm_dict["fn"], gan_cm_dict["tp"]],
                        ]
                    ),
                }
                viz.plot_confusion_matrices(
                    cm_data,
                    title=f'Comparação de Matrizes de Confusão - {dataset.replace("_", " ").upper()}',
                    filename=f"confusion_matrices_{dataset}",
                )

    def run_all(self):
        """Run all visualization generation."""
        print("\n" + "=" * 70)
        print("TCC VISUALIZATION MASTER GENERATOR")
        print("=" * 70)
        print("\nThis script will generate:")
        print("  ✓ Individual ROC curves (6 plots)")
        print("  ✓ Individual PR curves (6 plots)")
        print("  ✓ Confusion matrices (6 plots)")
        print("  ✓ Score distributions (6 plots)")
        print("  ✓ Threshold analysis (6 plots)")
        print("  ✓ Regenerated training histories (6 plots)")
        print("  ✓ Comparison plots (9 plots)")
        print("\nTotal: ~45 new/improved plots\n")

        self.generate_all_individual_plots()

        self.generate_comparison_plots()

        print("\n" + "=" * 70)
        print("✅ ALL VISUALIZATIONS GENERATED SUCCESSFULLY!")
        print("=" * 70)
        print(f"\nResults saved to: {self.results_dir}")
        print(
            "  - Individual plots: results/{{dataset}}/{{model}}/baseline/pointwise_evaluation/"
        )
        print("  - Comparison plots: results/comparisons/")
        print()


def main():
    parser = argparse.ArgumentParser(
        description="Generate all visualizations for TCC project"
    )
    parser.add_argument(
        "--results-dir", type=str, default="../results", help="Results directory"
    )
    parser.add_argument(
        "--individual-only",
        action="store_true",
        help="Generate only individual plots (skip comparisons)",
    )
    parser.add_argument(
        "--comparisons-only",
        action="store_true",
        help="Generate only comparison plots (skip individual)",
    )

    args = parser.parse_args()

    generator = VisualizationGenerator(results_dir=args.results_dir)

    if args.comparisons_only:
        generator.generate_comparison_plots()
    elif args.individual_only:
        generator.generate_all_individual_plots()
    else:
        generator.run_all()


if __name__ == "__main__":
    main()
