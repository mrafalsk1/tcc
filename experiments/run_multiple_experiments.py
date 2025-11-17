import argparse
import subprocess
import sys
from pathlib import Path
import json
import yaml
import time
from datetime import datetime
import numpy as np


def run_single_experiment(
    model_name,
    seed,
    epochs,
    batch_size,
    output_base_dir,
    gpu=True,
    config_path="../config.yaml",
):
    """
    Run a single experiment with specified parameters.

    Args:
        model_name: Name of model ('vae' or 'ganomaly')
        seed: Random seed
        epochs: Number of training epochs
        batch_size: Batch size
        output_base_dir: Base directory for outputs
        gpu: Whether to use GPU
        config_path: Path to config file

    Returns:
        Tuple of (success, experiment_dir, metrics)
    """
    exp_name = f"{model_name}_seed_{seed}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    exp_dir = output_base_dir / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*80}")
    print(f"Running experiment: {exp_name}")
    print(f"{'='*80}")
    print(f"Model: {model_name}")
    print(f"Seed: {seed}")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Device: {'GPU' if gpu else 'CPU'}")
    print(f"Output: {exp_dir}")
    print(f"{'='*80}\n")

    cmd = [
        sys.executable,
        "train_baseline.py",
        "--model",
        model_name,
        "--epochs",
        str(epochs),
        "--batch-size",
        str(batch_size),
        "--seed",
        str(seed),
        "--output-dir",
        str(exp_dir),
        "--config",
        config_path,
    ]

    if gpu:
        cmd.append("--gpu")
    else:
        cmd.append("--cpu")

    try:
        start_time = time.time()
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        elapsed_time = time.time() - start_time

        print(f"\n✓ Training completed successfully in {elapsed_time:.2f}s")

        metrics_file = exp_dir / model_name / "baseline" / "training_history.json"
        if metrics_file.exists():
            with open(metrics_file, "r") as f:
                training_history = json.load(f)
        else:
            training_history = {}

        print("\nRunning point-level evaluation...")
        checkpoint_path = exp_dir / model_name / "baseline" / "best_model.pt"

        eval_cmd = [
            sys.executable,
            "evaluate_pointwise.py",
            "--model",
            model_name,
            "--checkpoint",
            str(checkpoint_path),
            "--output-dir",
            str(exp_dir / "pointwise_evaluation"),
        ]

        if not gpu:
            eval_cmd.append("--cpu")

        eval_result = subprocess.run(
            eval_cmd, check=True, capture_output=True, text=True
        )

        eval_metrics_file = exp_dir / "pointwise_evaluation" / "pointwise_metrics.json"
        if eval_metrics_file.exists():
            with open(eval_metrics_file, "r") as f:
                eval_metrics = json.load(f)
        else:
            eval_metrics = {}

        combined_metrics = {
            "seed": seed,
            "model": model_name,
            "epochs": epochs,
            "batch_size": batch_size,
            "training_time_seconds": elapsed_time,
            "training_history": training_history,
            "evaluation_metrics": eval_metrics,
            "experiment_dir": str(exp_dir),
            "timestamp": datetime.now().isoformat(),
        }

        with open(exp_dir / "experiment_summary.json", "w") as f:
            json.dump(combined_metrics, f, indent=2)

        print(f"✓ Evaluation completed successfully")
        print(f"\nFinal metrics:")
        print(
            f"  ROC-AUC: {eval_metrics.get('roc_auc', 'N/A'):.4f}"
            if "roc_auc" in eval_metrics
            else "  ROC-AUC: N/A"
        )
        print(
            f"  PR-AUC:  {eval_metrics.get('pr_auc', 'N/A'):.4f}"
            if "pr_auc" in eval_metrics
            else "  PR-AUC: N/A"
        )

        return True, exp_dir, combined_metrics

    except subprocess.CalledProcessError as e:
        print(f"\n✗ Experiment failed!")
        print(f"Error: {e}")
        print(f"Stdout: {e.stdout}")
        print(f"Stderr: {e.stderr}")
        return False, exp_dir, None


def main():
    parser = argparse.ArgumentParser(
        description="Run multiple experiments for statistical analysis"
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=["vae", "ganomaly"],
        choices=["vae", "ganomaly"],
        help="Models to train",
    )
    parser.add_argument(
        "--n-runs", type=int, default=5, help="Number of runs per model (default: 5)"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of epochs (default: use config.yaml)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=64, help="Batch size (default: 64)"
    )
    parser.add_argument(
        "--start-seed", type=int, default=42, help="Starting seed (default: 42)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="../results/multi_run_experiments",
        help="Output directory",
    )
    parser.add_argument(
        "--config", type=str, default="../config.yaml", help="Path to config file"
    )
    parser.add_argument("--cpu", action="store_true", help="Use CPU instead of GPU")
    parser.add_argument(
        "--continue-on-failure",
        action="store_true",
        help="Continue running experiments if one fails",
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    if args.epochs is None:
        args.epochs = config["training"]["epochs"]

    seeds = [args.start_seed + i for i in range(args.n_runs)]

    print("\n" + "=" * 80)
    print("MULTIPLE EXPERIMENT RUNNER")
    print("=" * 80)
    print(f"Models: {', '.join(args.models)}")
    print(f"Number of runs per model: {args.n_runs}")
    print(f"Seeds: {seeds}")
    print(f"Epochs per run: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Device: {'CPU' if args.cpu else 'GPU'}")
    print(f"Output directory: {output_dir}")
    print("=" * 80)

    all_results = {}

    for model_name in args.models:
        print(f"\n\n{'#'*80}")
        print(f"# Running {args.n_runs} experiments for {model_name.upper()}")
        print(f"{'#'*80}\n")

        model_results = {
            "model": model_name,
            "n_runs": args.n_runs,
            "completed_runs": 0,
            "failed_runs": 0,
            "experiments": [],
        }

        for i, seed in enumerate(seeds):
            print(f"\n[Run {i+1}/{args.n_runs}] Seed: {seed}")

            success, exp_dir, metrics = run_single_experiment(
                model_name=model_name,
                seed=seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                output_base_dir=output_dir / model_name,
                gpu=not args.cpu,
                config_path=args.config,
            )

            if success:
                model_results["completed_runs"] += 1
                model_results["experiments"].append(metrics)
            else:
                model_results["failed_runs"] += 1
                if not args.continue_on_failure:
                    print(
                        "\n✗ Stopping due to failure (use --continue-on-failure to override)"
                    )
                    break

        all_results[model_name] = model_results

        with open(output_dir / f"{model_name}_all_runs.json", "w") as f:
            json.dump(model_results, f, indent=2)

        print(f"\n{'='*80}")
        print(f"{model_name.upper()} SUMMARY")
        print(f"{'='*80}")
        print(f"Completed runs: {model_results['completed_runs']}/{args.n_runs}")
        print(f"Failed runs: {model_results['failed_runs']}")

        if model_results["completed_runs"] > 0:
            roc_aucs = [
                exp["evaluation_metrics"].get("roc_auc", np.nan)
                for exp in model_results["experiments"]
            ]
            roc_aucs = [x for x in roc_aucs if not np.isnan(x)]

            if len(roc_aucs) > 0:
                print(f"\nROC-AUC Statistics:")
                print(f"  Mean: {np.mean(roc_aucs):.4f}")
                print(f"  Std:  {np.std(roc_aucs, ddof=1):.4f}")
                print(f"  Min:  {np.min(roc_aucs):.4f}")
                print(f"  Max:  {np.max(roc_aucs):.4f}")
        print(f"{'='*80}\n")

    summary = {
        "experiment_date": datetime.now().isoformat(),
        "configuration": {
            "models": args.models,
            "n_runs": args.n_runs,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "seeds": seeds,
            "device": "CPU" if args.cpu else "GPU",
        },
        "results": all_results,
    }

    summary_path = output_dir / "experiment_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 80)
    print("ALL EXPERIMENTS COMPLETED")
    print("=" * 80)
    print(f"\nResults saved to: {output_dir}")
    print(f"Summary file: {summary_path}")

    print("\n" + "=" * 80)
    print("OVERALL SUMMARY")
    print("=" * 80)
    for model_name, results in all_results.items():
        print(f"\n{model_name.upper()}:")
        print(f"  Completed: {results['completed_runs']}/{args.n_runs}")
        print(f"  Failed: {results['failed_runs']}")


if __name__ == "__main__":
    main()
