import argparse
import json
import sys
from pathlib import Path
import numpy as np
import yaml
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from tqdm import tqdm

sys.path.append("..")

from models.baselines import (
    IsolationForestBaseline,
    ZScoreBaseline,
    MADBaseline,
    OneClassSVMBaseline,
)


def load_data(data_dir: Path):
    """Load preprocessed data."""
    train_data = np.load(data_dir / "train_data.npy")
    train_labels = np.load(data_dir / "train_labels.npy")
    test_data = np.load(data_dir / "test_data.npy")
    test_labels = np.load(data_dir / "test_labels.npy")

    test_point_labels = np.load(data_dir / "test_point_labels.npy")

    return train_data, train_labels, test_data, test_labels, test_point_labels


def evaluate_baseline(model, model_name, train_data, test_data, test_labels):
    """Evaluate a single baseline model."""
    print(f"\n{'='*60}")
    print(f"Evaluating {model_name}")
    print(f"{'='*60}\n")

    print("Training...")
    model.fit(train_data)

    print("Predicting...")
    scores = model.decision_function(test_data)
    predictions = model.predict(test_data)

    print("Computing metrics...")
    results = {
        "model": model_name,
        "roc_auc": float(roc_auc_score(test_labels, scores)),
        "pr_auc": float(average_precision_score(test_labels, scores)),
        "precision": float(precision_score(test_labels, predictions, zero_division=0)),
        "recall": float(recall_score(test_labels, predictions, zero_division=0)),
        "f1": float(f1_score(test_labels, predictions, zero_division=0)),
    }

    print(f"\nResults:")
    print(f"  ROC-AUC:   {results['roc_auc']:.4f}")
    print(f"  PR-AUC:    {results['pr_auc']:.4f}")
    print(f"  Precision: {results['precision']:.4f}")
    print(f"  Recall:    {results['recall']:.4f}")
    print(f"  F1-Score:  {results['f1']:.4f}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate baseline models")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="../data/processed/",
        help="Path to processed data",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="../results/baselines/",
        help="Output directory",
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("BASELINE MODEL EVALUATION")
    print("=" * 80)

    print("\nLoading data...")
    data_dir = Path(args.data_dir)
    train_data, train_labels, test_data, test_labels, test_point_labels = load_data(
        data_dir
    )

    print(f"Train data: {train_data.shape}")
    print(f"Test data: {test_data.shape}")
    print(f"Test anomalies: {test_labels.sum()} ({100*test_labels.mean():.1f}%)")

    baselines = {
        "Isolation Forest": IsolationForestBaseline(
            contamination=0.1, n_estimators=100
        ),
        "Z-Score (threshold=3.0)": ZScoreBaseline(threshold=3.0),
        "MAD (threshold=3.5)": MADBaseline(threshold=3.5),
        "One-Class SVM": OneClassSVMBaseline(nu=0.1),
    }

    all_results = []

    for name, model in baselines.items():
        try:
            results = evaluate_baseline(model, name, train_data, test_data, test_labels)
            all_results.append(results)
        except Exception as e:
            print(f"\nError evaluating {name}: {e}")
            continue

    results_path = output_dir / "baseline_results.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*80}")
    print(f"Results saved to: {results_path}")

    print(f"\n{'='*80}")
    print("BASELINE COMPARISON")
    print(f"{'='*80}")
    print(f"{'Model':<30} {'ROC-AUC':>10} {'PR-AUC':>10} {'F1-Score':>10}")
    print("-" * 80)

    for result in all_results:
        print(
            f"{result['model']:<30} "
            f"{result['roc_auc']:>10.4f} "
            f"{result['pr_auc']:>10.4f} "
            f"{result['f1']:>10.4f}"
        )

    print("=" * 80)

    best_model = max(all_results, key=lambda x: x["roc_auc"])
    print(
        f"\nBest baseline: {best_model['model']} (ROC-AUC: {best_model['roc_auc']:.4f})"
    )

    print("\n" + "=" * 80)
    print("Evaluation complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
