import argparse
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

sys.path.append(str(Path(__file__).parent.parent))

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("husl")
plt.rcParams["figure.figsize"] = (16, 10)
plt.rcParams["font.size"] = 11
plt.rcParams["axes.labelsize"] = 12
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["xtick.labelsize"] = 10
plt.rcParams["ytick.labelsize"] = 10
plt.rcParams["legend.fontsize"] = 10


def load_results(results_dir):
    """Load point-level evaluation results."""
    results_dir = Path(results_dir)

    point_scores = np.load(results_dir / "point_scores.npy")
    point_labels = np.load(results_dir / "point_labels.npy")
    point_predictions = np.load(results_dir / "point_predictions.npy")

    with open(results_dir / "pointwise_metrics.json", "r") as f:
        point_metrics = json.load(f)

    return point_scores, point_labels, point_predictions, point_metrics


def compute_window_level_metrics(
    point_labels, point_predictions, window_size=100, stride=1
):
    """
    Convert point-level predictions back to window-level for comparison.

    Window is labeled as anomaly if ANY point within it is anomalous.
    """
    n_points = len(point_labels)
    n_windows = (n_points - window_size) // stride + 1

    window_labels = []
    window_predictions = []

    for i in range(n_windows):
        start = i * stride
        end = start + window_size

        window_label = 1 if np.any(point_labels[start:end] == 1) else 0
        window_pred = 1 if np.any(point_predictions[start:end] == 1) else 0

        window_labels.append(window_label)
        window_predictions.append(window_pred)

    window_labels = np.array(window_labels)
    window_predictions = np.array(window_predictions)

    precision = precision_score(window_labels, window_predictions, zero_division=0)
    recall = recall_score(window_labels, window_predictions, zero_division=0)
    f1 = f1_score(window_labels, window_predictions, zero_division=0)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "n_windows": n_windows,
        "n_anomalous_windows": np.sum(window_labels),
    }


def analyze_anomaly_density_in_windows(point_labels, window_size=100, stride=1):
    """
    Analyze what percentage of points within anomalous windows are actually anomalous.
    This demonstrates why window-level evaluation can be misleading.
    """
    n_points = len(point_labels)
    n_windows = (n_points - window_size) // stride + 1

    anomaly_densities = []

    for i in range(n_windows):
        start = i * stride
        end = start + window_size

        window_labels = point_labels[start:end]

        if np.any(window_labels == 1):
            density = np.mean(window_labels) * 100
            anomaly_densities.append(density)

    return np.array(anomaly_densities)


def create_comparison_plot(point_metrics, window_metrics, output_path):
    """
    Create bar chart comparing window-level vs point-level metrics.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    metrics_names = ["Precisão", "Revocação", "F1-Score"]
    point_values = [
        point_metrics["standard_metrics"]["precision"],
        point_metrics["standard_metrics"]["recall"],
        point_metrics["standard_metrics"]["f1"],
    ]
    window_values = [
        window_metrics["precision"],
        window_metrics["recall"],
        window_metrics["f1"],
    ]

    x = np.arange(len(metrics_names))
    width = 0.35

    bars1 = ax.bar(
        x - width / 2,
        window_values,
        width,
        label="Nível de Janela",
        color="#3498db",
        alpha=0.8,
        edgecolor="black",
        linewidth=1.2,
    )
    bars2 = ax.bar(
        x + width / 2,
        point_values,
        width,
        label="Nível de Ponto",
        color="#e74c3c",
        alpha=0.8,
        edgecolor="black",
        linewidth=1.2,
    )

    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.02,
                f"{height:.3f}",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )

    ax.set_ylabel("Pontuação", fontweight="bold")
    ax.set_title(
        "Comparação: Avaliação em Nível de Janela vs Nível de Ponto",
        fontweight="bold",
        pad=15,
        fontsize=14,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names)
    ax.legend(loc="upper right", framealpha=0.9, fontsize=11)
    ax.set_ylim([0, 1.05])
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    explanation = (
        "Nível de Janela: Métricas INFLADAS - credita detecção de janela inteira (~100 points) quando apenas ~60% são anômalos\n"
        "Nível de Ponto: Métricas HONESTAS - penaliza localização imprecisa, identifica timesteps EXATOS das anomalias"
    )
    ax.text(
        0.5,
        -0.22,
        explanation,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=10,
        weight="bold",
        bbox=dict(
            boxstyle="round",
            facecolor="#fff3cd",
            alpha=0.8,
            edgecolor="#ff6b6b",
            linewidth=2,
        ),
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"  ✓ Saved metrics comparison to {output_path}")
    plt.close()


def create_example_scenario_plot(
    point_labels, point_scores, point_predictions, output_path
):
    """
    Show a concrete example segment demonstrating the difference.
    Pick a window where the model detects some (but not all) anomalies.
    """
    window_size = 100

    best_start = 0
    best_f1 = 0
    best_density = 0

    for i in range(0, len(point_labels) - window_size, 10):
        window_labels = point_labels[i : i + window_size]
        window_preds = point_predictions[i : i + window_size]

        tp = np.sum((window_preds == 1) & (window_labels == 1))
        fp = np.sum((window_preds == 1) & (window_labels == 0))
        fn = np.sum((window_preds == 0) & (window_labels == 1))

        density = np.mean(window_labels)

        if 0.10 < density < 0.40 and tp > 0:
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = (
                2 * precision * recall / (precision + recall)
                if (precision + recall) > 0
                else 0
            )

            if f1 > best_f1 and f1 > 0.3:
                best_start = i
                best_f1 = f1
                best_density = density

    if best_f1 == 0:
        for i in range(0, len(point_labels) - window_size, 10):
            window_labels = point_labels[i : i + window_size]
            window_preds = point_predictions[i : i + window_size]
            tp = np.sum((window_preds == 1) & (window_labels == 1))
            density = np.mean(window_labels)

            if tp > 5 and 0.10 < density < 0.40:
                best_start = i
                best_density = density
                break

    start = best_start
    end = start + window_size

    segment_labels = point_labels[start:end]
    segment_scores = point_scores[start:end]
    segment_predictions = point_predictions[start:end]

    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 2, height_ratios=[2, 1.2, 0.8], hspace=0.5, wspace=0.3)

    ax_main = fig.add_subplot(gs[0, :])

    timesteps = np.arange(window_size)
    ax_main.plot(
        timesteps,
        segment_scores,
        color="#2c3e50",
        linewidth=2,
        label="Pontuação de Anomalia",
    )

    anomaly_mask = segment_labels == 1
    ax_main.scatter(
        timesteps[anomaly_mask],
        segment_scores[anomaly_mask],
        color="red",
        s=100,
        zorder=5,
        marker="o",
        label=f"True Anomalies ({np.sum(anomaly_mask)} points)",
    )

    pred_mask = segment_predictions == 1
    ax_main.scatter(
        timesteps[pred_mask],
        segment_scores[pred_mask] - 0.5,
        color="blue",
        s=80,
        zorder=4,
        marker="s",
        alpha=0.6,
        label=f"Predicted Anomalies ({np.sum(pred_mask)} points)",
    )

    ax_main.set_xlabel("Timestep dentro da Janela de 100 pontos", fontweight="bold")
    ax_main.set_ylabel("Pontuação de Anomalia", fontweight="bold")
    ax_main.set_title(
        f"Exemplo: Janela com {best_density*100:.1f}% Pontos Anômalos",
        fontweight="bold",
        fontsize=14,
    )
    ax_main.legend(loc="upper right", fontsize=10)
    ax_main.grid(True, alpha=0.3)

    ax_window = fig.add_subplot(gs[1, 0])
    ax_window.axis("off")

    window_label = 1 if np.any(segment_labels == 1) else 0
    window_pred = 1 if np.any(segment_predictions == 1) else 0

    window_correct = "✓" if window_label == window_pred else "✗"
    window_text = f"""
Avaliação em Nível de Janela: {window_correct}

Rótulo: {'ANÔMALO' if window_label == 1 else 'NORMAL'}
Predição: {'ANÔMALO' if window_pred == 1 else 'NORMAL'}

Problema: Trata TODOS {window_size} pontos identicamente
       mas apenas {np.sum(anomaly_mask)} são verdadeiramente anômalos!

Limitação: Não distingue quais
            timesteps específicos são anômalos

Imprecisão: {100 - best_density*100:.1f}% dos pontos rotulados
             são na verdade NORMAIS
"""

    ax_window.text(
        0.1,
        0.95,
        window_text,
        transform=ax_window.transAxes,
        fontsize=9,
        family="monospace",
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="#3498db", alpha=0.2),
    )

    # Bottom right: Point-level perspective
    ax_point = fig.add_subplot(gs[1, 1])
    ax_point.axis("off")

    tp = np.sum((segment_predictions == 1) & (segment_labels == 1))
    fp = np.sum((segment_predictions == 1) & (segment_labels == 0))
    fn = np.sum((segment_predictions == 0) & (segment_labels == 1))

    point_precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    point_recall = tp / (tp + fn) if (tp + fn) > 0 else 0

    point_f1 = (
        2 * point_precision * point_recall / (point_precision + point_recall)
        if (point_precision + point_recall) > 0
        else 0
    )
    point_text = f"""
Avaliação em Nível de Ponto:

Matriz de Confusão:
  Verdadeiros Positivos:  {tp} points
  Falsos Positivos: {fp} points
  Falsos Negativos: {fn} points

Métricas:
  Precision: {point_precision:.3f}
  Recall:    {point_recall:.3f}
  F1-Score:  {point_f1:.3f}

✓ Vantagem: Identifica EXATAMENTE quais
             timesteps são anômalos

✓ Permite: Análise precisa da causa raiz
"""

    ax_point.text(
        0.1,
        0.95,
        point_text,
        transform=ax_point.transAxes,
        fontsize=9,
        family="monospace",
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="#e74c3c", alpha=0.2),
    )

    # Bottom: Visual representation
    ax_visual = fig.add_subplot(gs[2, :])

    # Create colored bar showing point classifications
    colors = []
    for i in range(window_size):
        if segment_labels[i] == 1 and segment_predictions[i] == 1:
            colors.append("#27ae60")  # TP - Green
        elif segment_labels[i] == 0 and segment_predictions[i] == 1:
            colors.append("#e74c3c")  # FP - Red
        elif segment_labels[i] == 1 and segment_predictions[i] == 0:
            colors.append("#f39c12")  # FN - Orange
        else:
            colors.append("#95a5a6")  # TN - Gray

    ax_visual.bar(
        timesteps, np.ones(window_size), color=colors, width=1.0, edgecolor="none"
    )
    ax_visual.set_xlim([-1, window_size])
    ax_visual.set_ylim([0, 1])
    ax_visual.set_xlabel("Timestep", fontweight="bold")
    ax_visual.set_yticks([])
    ax_visual.set_title("Classificação Ponto-a-Ponto", fontweight="bold")

    # Legend
    legend_elements = [
        mpatches.Patch(color="#27ae60", label=f"Verdadeiro Positivo ({tp})"),
        mpatches.Patch(color="#e74c3c", label=f"Falso Positivo ({fp})"),
        mpatches.Patch(color="#f39c12", label=f"Falso Negativo ({fn})"),
        mpatches.Patch(color="#95a5a6", label="Verdadeiro Negativo"),
    ]
    ax_visual.legend(handles=legend_elements, loc="upper right", ncol=4, fontsize=9)

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"  ✓ Saved example scenario to {output_path}")
    plt.close()


def create_density_distribution_plot(anomaly_densities, output_path):
    """
    Show distribution of anomaly density within anomalous windows.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram
    ax1.hist(anomaly_densities, bins=30, color="#3498db", alpha=0.7, edgecolor="black")
    ax1.axvline(
        np.median(anomaly_densities),
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Mediana = {np.median(anomaly_densities):.1f}%",
    )
    ax1.set_xlabel("Densidade de Anomalia dentro da Janela (%)", fontweight="bold")
    ax1.set_ylabel("Número de Janelas", fontweight="bold")
    ax1.set_title(
        "Distribuição da Densidade de Anomalias em Janelas Anômalas", fontweight="bold"
    )
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    # Statistics box
    ax2.axis("off")

    stats_text = f"""
Estatísticas de Densidade de Anomalia:
{'='*40}

Janelas analisadas: {len(anomaly_densities)}

Densidade mediana: {np.median(anomaly_densities):.1f}%
Densidade média: {np.mean(anomaly_densities):.1f}%
Densidade mínima: {np.min(anomaly_densities):.1f}%
Densidade máxima: {np.max(anomaly_densities):.1f}%

Janelas com < 25% anômalos: {np.sum(anomaly_densities < 25)} ({100*np.sum(anomaly_densities < 25)/len(anomaly_densities):.1f}%)
Janelas com < 50% anômalos: {np.sum(anomaly_densities < 50)} ({100*np.sum(anomaly_densities < 50)/len(anomaly_densities):.1f}%)

{'='*40}

Insight Chave:
A maioria das "janelas anômalas" contém
predominantemente pontos NORMAIS!

É por isso que avaliação em nível de janela
infla métricas de desempenho - ela
não penaliza localização imprecisa.

Avaliação em nível de ponto resolve isso
avaliando cada timestep individualmente.
"""

    ax2.text(
        0.1,
        0.95,
        stats_text,
        transform=ax2.transAxes,
        fontsize=10,
        family="monospace",
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.5),
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"  ✓ Saved density distribution to {output_path}")
    plt.close()


def create_aggregation_methodology_plot(output_path):
    """
    Visual explanation of how point-level scores are aggregated from overlapping windows.
    """
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    # Top: Show overlapping windows
    ax1 = axes[0]

    window_size = 10  # Simplified for visualization
    n_points = 15
    stride = 1

    # Draw points
    points = np.arange(n_points)
    ax1.scatter(
        points,
        np.zeros(n_points),
        s=200,
        c="lightblue",
        edgecolors="black",
        linewidths=2,
        zorder=5,
    )

    # Draw overlapping windows
    colors = plt.cm.Set3(np.linspace(0, 1, window_size))
    for i in range(n_points - window_size + 1):
        start = i
        end = i + window_size - 1
        y_offset = -0.5 - i * 0.3

        # Draw window rectangle
        rect = mpatches.Rectangle(
            (start - 0.4, y_offset - 0.2),
            window_size - 0.2,
            0.4,
            linewidth=2,
            edgecolor=colors[i],
            facecolor=colors[i],
            alpha=0.3,
        )
        ax1.add_patch(rect)

        ax1.text(
            start + window_size / 2 - 0.5,
            y_offset,
            f"W{i}",
            ha="center",
            va="center",
            fontweight="bold",
        )

    # Annotate
    ax1.text(
        7, 0.5, "Pontos na Série Temporal", ha="center", fontsize=12, fontweight="bold"
    )
    ax1.text(
        -2,
        -3,
        "Sobreposição de\nJanelas\n(stride=1)",
        ha="center",
        va="center",
        fontsize=10,
        style="italic",
    )

    ax1.set_xlim([-3, n_points + 1])
    ax1.set_ylim([-6, 1])
    ax1.axis("off")
    ax1.set_title(
        "Passo 1: Modelo Calcula Pontuação de Anomalia para Cada Janela",
        fontweight="bold",
        fontsize=13,
        pad=10,
    )

    # Bottom: Show aggregation
    ax2 = axes[1]

    # Example point coverage
    example_point = 7
    covering_windows = []
    for i in range(n_points - window_size + 1):
        if i <= example_point <= i + window_size - 1:
            covering_windows.append(i)

    # Draw example
    y_positions = np.arange(len(covering_windows))
    example_scores = [0.3, 0.5, 0.4, 0.6, 0.7, 0.5, 0.4, 0.3, 0.6, 0.5][
        : len(covering_windows)
    ]

    bars = ax2.barh(
        y_positions, example_scores, color="#3498db", alpha=0.7, edgecolor="black"
    )

    for i, (window_id, score) in enumerate(zip(covering_windows, example_scores)):
        ax2.text(score + 0.02, i, f"{score:.2f}", va="center", fontweight="bold")
        ax2.text(-0.02, i, f"W{window_id}", va="center", ha="right", fontsize=9)

    mean_score = np.mean(example_scores)
    ax2.axvline(
        mean_score,
        color="red",
        linestyle="--",
        linewidth=3,
        label=f"Média = {mean_score:.3f}",
    )

    ax2.set_xlabel("Pontuação de Anomalia da Janela", fontweight="bold")
    ax2.set_ylabel("Janelas Covering Point 7", fontweight="bold")
    ax2.set_title(
        f"Step 2: Aggregate Scores from {len(covering_windows)} Janelas Covering Point 7",
        fontweight="bold",
        fontsize=13,
    )
    ax2.legend(loc="lower right", fontsize=11)
    ax2.grid(axis="x", alpha=0.3)
    ax2.set_xlim([0, 1.0])

    # Add explanation
    explanation = (
        f"Pontuação em nível de ponto = Média de todas as pontuações de janelas cobrindo aquele ponto\n"
        f"Each point (except edges) is covered by ~{window_size} windows with stride=1\n"
        f"Esta agregação fornece pontuação robusta de anomalia em nível de ponto"
    )
    fig.text(
        0.5,
        0.02,
        explanation,
        ha="center",
        fontsize=10,
        style="italic",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.3),
    )

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"  ✓ Saved aggregation methodology to {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Generate visualizations justifying point-wise evaluation"
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="../results/vae/baseline/pointwise_evaluation",
        help="Directory containing point-level results",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="../data/processed",
        help="Directory containing processed data",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="../results/pointwise_justification",
        help="Output directory for plots",
    )
    parser.add_argument(
        "--window-size", type=int, default=100, help="Window size used in evaluation"
    )

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("GENERATING POINT-WISE EVALUATION JUSTIFICATION PLOTS")
    print("=" * 70 + "\n")

    # Load results
    print("Loading point-level results...")
    results_dir = Path(args.results_dir)
    point_scores, point_labels, point_predictions, point_metrics = load_results(
        results_dir
    )
    print(f"  ✓ Loaded {len(point_labels)} points")

    # Compute window-level metrics for comparison
    print("\nComputing window-level metrics for comparison...")
    window_metrics = compute_window_level_metrics(
        point_labels, point_predictions, window_size=args.window_size, stride=1
    )
    print(f"  ✓ Computed metrics for {window_metrics['n_windows']} windows")
    print(f"    Window-level F1: {window_metrics['f1']:.4f}")
    print(f"    Point-level F1:  {point_metrics['standard_metrics']['f1']:.4f}")

    # Analyze anomaly density
    print("\nAnalyzing anomaly density in windows...")
    anomaly_densities = analyze_anomaly_density_in_windows(
        point_labels, window_size=args.window_size, stride=1
    )
    print(f"  ✓ Analyzed {len(anomaly_densities)} anomalous windows")
    print(f"    Median anomaly density: {np.median(anomaly_densities):.1f}%")

    # Generate plots
    print("\nGenerating visualizations...\n")

    # Plot 1: Metrics comparison
    create_comparison_plot(
        point_metrics, window_metrics, output_dir / "plot1_window_vs_point_metrics.png"
    )

    # Plot 2: Example scenario
    create_example_scenario_plot(
        point_labels,
        point_scores,
        point_predictions,
        output_dir / "plot2_example_scenario.png",
    )

    # Plot 3: Density distribution
    create_density_distribution_plot(
        anomaly_densities, output_dir / "plot3_anomaly_density_distribution.png"
    )

    # Plot 4: Aggregation methodology
    create_aggregation_methodology_plot(
        output_dir / "plot4_aggregation_methodology.png"
    )

    # Save comparison metrics
    comparison = {
        "window_level": {
            "precision": float(window_metrics["precision"]),
            "recall": float(window_metrics["recall"]),
            "f1": float(window_metrics["f1"]),
            "n_windows": int(window_metrics["n_windows"]),
            "n_anomalous_windows": int(window_metrics["n_anomalous_windows"]),
        },
        "point_level": {
            "precision": float(point_metrics["standard_metrics"]["precision"]),
            "recall": float(point_metrics["standard_metrics"]["recall"]),
            "f1": float(point_metrics["standard_metrics"]["f1"]),
        },
        "anomaly_density_stats": {
            "median": float(np.median(anomaly_densities)),
            "mean": float(np.mean(anomaly_densities)),
            "min": float(np.min(anomaly_densities)),
            "max": float(np.max(anomaly_densities)),
            "windows_below_25_percent": int(np.sum(anomaly_densities < 25)),
            "windows_below_50_percent": int(np.sum(anomaly_densities < 50)),
        },
    }

    comparison_path = output_dir / "window_vs_point_comparison.json"
    with open(comparison_path, "w") as f:
        json.dump(comparison, f, indent=2)

    print("\n" + "=" * 70)
    print(f"✓ ALL PLOTS SAVED TO: {output_dir}")
    print("=" * 70)
    print(f"\nComparison metrics saved to: {comparison_path}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
