import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    average_precision_score,
)
from typing import Dict, Tuple, Optional
import matplotlib.pyplot as plt


class AnomalyDetectionMetrics:
    """
    Comprehensive metrics for anomaly detection evaluation.
    """

    def __init__(
        self, labels: np.ndarray, scores: np.ndarray, threshold: Optional[float] = None
    ):
        """
        Initialize metrics calculator.

        Args:
            labels: Ground truth labels (0=normal, 1=anomaly)
            scores: Anomaly scores (higher = more anomalous)
            threshold: Decision threshold (if None, will be optimized)
        """
        self.labels = labels
        self.scores = scores
        self.threshold = threshold

        if self.threshold is None:
            self.threshold = self._find_optimal_threshold()

        self.predictions = (scores >= self.threshold).astype(int)

    def _find_optimal_threshold(self) -> float:
        """
        Find optimal threshold that maximizes F1 score.

        Returns:
            Optimal threshold
        """
        precision, recall, thresholds = precision_recall_curve(self.labels, self.scores)
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
        optimal_idx = np.argmax(f1_scores)

        if optimal_idx < len(thresholds):
            return thresholds[optimal_idx]
        else:
            return np.median(self.scores)

    def compute_all_metrics(self) -> Dict[str, float]:
        """
        Compute all evaluation metrics.

        Returns:
            Dictionary of metric names and values
        """
        metrics = {}

        metrics["roc_auc"] = self.roc_auc()

        metrics["precision"] = self.precision()
        metrics["recall"] = self.recall()
        metrics["f1_score"] = self.f1_score()

        metrics["average_precision"] = self.average_precision()

        tn, fp, fn, tp = self.confusion_matrix().ravel()
        metrics["true_positives"] = int(tp)
        metrics["false_positives"] = int(fp)
        metrics["true_negatives"] = int(tn)
        metrics["false_negatives"] = int(fn)
        metrics["specificity"] = tn / (tn + fp) if (tn + fp) > 0 else 0
        metrics["false_positive_rate"] = fp / (fp + tn) if (fp + tn) > 0 else 0

        metrics["threshold"] = self.threshold

        return metrics

    def roc_auc(self) -> float:
        """
        Compute ROC-AUC score.

        Returns:
            ROC-AUC score
        """
        return roc_auc_score(self.labels, self.scores)

    def precision(self) -> float:
        """
        Compute precision.

        Returns:
            Precision score
        """
        return precision_score(self.labels, self.predictions, zero_division=0)

    def recall(self) -> float:
        """
        Compute recall (sensitivity).

        Returns:
            Recall score
        """
        return recall_score(self.labels, self.predictions, zero_division=0)

    def f1_score(self) -> float:
        """
        Compute F1 score.

        Returns:
            F1 score
        """
        return f1_score(self.labels, self.predictions, zero_division=0)

    def average_precision(self) -> float:
        """
        Compute average precision (area under PR curve).

        Returns:
            Average precision score
        """
        return average_precision_score(self.labels, self.scores)

    def confusion_matrix(self) -> np.ndarray:
        """
        Compute confusion matrix.

        Returns:
            Confusion matrix [[TN, FP], [FN, TP]]
        """
        return confusion_matrix(self.labels, self.predictions)

    def precision_at_k(self, k: int) -> float:
        """
        Compute precision at top-k predictions.

        Args:
            k: Number of top predictions to consider

        Returns:
            Precision@k
        """
        top_k_indices = np.argsort(self.scores)[-k:]
        top_k_labels = self.labels[top_k_indices]
        return top_k_labels.sum() / k

    def recall_at_k(self, k: int) -> float:
        """
        Compute recall at top-k predictions.

        Args:
            k: Number of top predictions to consider

        Returns:
            Recall@k
        """
        top_k_indices = np.argsort(self.scores)[-k:]
        top_k_labels = self.labels[top_k_indices]
        total_anomalies = self.labels.sum()
        return top_k_labels.sum() / total_anomalies if total_anomalies > 0 else 0

    def get_roc_curve(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get ROC curve data.

        Returns:
            Tuple of (fpr, tpr, thresholds)
        """
        return roc_curve(self.labels, self.scores)

    def get_pr_curve(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get precision-recall curve data.

        Returns:
            Tuple of (precision, recall, thresholds)
        """
        return precision_recall_curve(self.labels, self.scores)

    def print_metrics(self):
        """Print all metrics in a formatted way."""
        metrics = self.compute_all_metrics()

        print("\n" + "=" * 60)
        print("Anomaly Detection Metrics")
        print("=" * 60)
        print(f"ROC-AUC:             {metrics['roc_auc']:.4f}")
        print(f"Average Precision:   {metrics['average_precision']:.4f}")
        print(f"Precision:           {metrics['precision']:.4f}")
        print(f"Recall:              {metrics['recall']:.4f}")
        print(f"F1 Score:            {metrics['f1_score']:.4f}")
        print(f"Specificity:         {metrics['specificity']:.4f}")
        print(f"FPR:                 {metrics['false_positive_rate']:.4f}")
        print(f"\nThreshold:           {metrics['threshold']:.4f}")
        print(f"\nConfusion Matrix:")
        print(
            f"  TP: {metrics['true_positives']:6d}  FP: {metrics['false_positives']:6d}"
        )
        print(
            f"  FN: {metrics['false_negatives']:6d}  TN: {metrics['true_negatives']:6d}"
        )
        print("=" * 60)


def point_adjust_scores(
    labels: np.ndarray, scores: np.ndarray, window: int = 10
) -> np.ndarray:
    """
    Apply point adjustment to anomaly scores.

    For each anomalous segment, assigns the maximum score within a window
    to all points in that segment. This accounts for detection delays.

    Args:
        labels: Ground truth labels
        scores: Anomaly scores
        window: Window size for adjustment

    Returns:
        Adjusted scores
    """
    adjusted_scores = scores.copy()

    anomaly_starts = []
    anomaly_ends = []

    in_anomaly = False
    for i, label in enumerate(labels):
        if label == 1 and not in_anomaly:
            anomaly_starts.append(i)
            in_anomaly = True
        elif label == 0 and in_anomaly:
            anomaly_ends.append(i - 1)
            in_anomaly = False

    if in_anomaly:
        anomaly_ends.append(len(labels) - 1)

    for start, end in zip(anomaly_starts, anomaly_ends):
        window_start = max(0, start - window)
        window_end = min(len(scores), end + window + 1)

        max_score = scores[window_start:window_end].max()

        adjusted_scores[start : end + 1] = max_score

    return adjusted_scores


def evaluate_multiple_runs(
    all_labels: list, all_scores: list
) -> Dict[str, Tuple[float, float]]:
    """
    Evaluate metrics across multiple runs and compute mean and std.

    Args:
        all_labels: List of label arrays from different runs
        all_scores: List of score arrays from different runs

    Returns:
        Dictionary of metric names to (mean, std) tuples
    """
    all_metrics = []

    for labels, scores in zip(all_labels, all_scores):
        evaluator = AnomalyDetectionMetrics(labels, scores)
        metrics = evaluator.compute_all_metrics()
        all_metrics.append(metrics)

    result = {}
    metric_names = ["roc_auc", "precision", "recall", "f1_score", "average_precision"]

    for name in metric_names:
        values = [m[name] for m in all_metrics]
        result[name] = (np.mean(values), np.std(values))

    return result


def print_comparison(baseline_metrics: Dict, compressed_metrics: Dict):
    """
    Print comparison between baseline and compressed model metrics.

    Args:
        baseline_metrics: Metrics from baseline model
        compressed_metrics: Metrics from compressed model
    """
    print("\n" + "=" * 70)
    print("Model Comparison: Baseline vs Compressed")
    print("=" * 70)
    print(f"{'Metric':<25} {'Baseline':<15} {'Compressed':<15} {'Difference':<15}")
    print("-" * 70)

    for metric in ["roc_auc", "precision", "recall", "f1_score", "average_precision"]:
        baseline_val = baseline_metrics[metric]
        compressed_val = compressed_metrics[metric]
        diff = compressed_val - baseline_val
        diff_pct = (diff / baseline_val * 100) if baseline_val > 0 else 0

        print(
            f"{metric:<25} {baseline_val:>6.4f}         {compressed_val:>6.4f}         "
            f"{diff:>+6.4f} ({diff_pct:>+5.1f}%)"
        )

    print("=" * 70)


if __name__ == "__main__":
    np.random.seed(42)

    n_samples = 1000
    n_anomalies = 100

    labels = np.zeros(n_samples)
    anomaly_indices = np.random.choice(n_samples, n_anomalies, replace=False)
    labels[anomaly_indices] = 1

    scores = np.random.randn(n_samples)
    scores[anomaly_indices] += 2.0

    evaluator = AnomalyDetectionMetrics(labels, scores)
    evaluator.print_metrics()

    for k in [10, 50, 100]:
        p_at_k = evaluator.precision_at_k(k)
        r_at_k = evaluator.recall_at_k(k)
        print(f"Precision@{k}: {p_at_k:.4f}, Recall@{k}: {r_at_k:.4f}")
