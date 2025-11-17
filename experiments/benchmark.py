import torch
import argparse
import yaml
from pathlib import Path
import sys
import json
import time

sys.path.append("..")

from models.vae import create_vae
from models.ganomaly import create_ganomaly
from data.scripts.dataset import create_dataloaders
from utils.benchmarking import (
    PerformanceBenchmark,
    compare_cpu_gpu_performance,
    compare_model_variants,
    TrainingBenchmark,
)
from utils.visualization import plot_speedup_comparison


def get_input_shape(config):
    """
    Get input shape from metadata or config.

    Args:
        config: Configuration dictionary

    Returns:
        Tuple of (window_size, n_features)
    """
    metadata_path = Path("../data/processed/metadata.yaml")
    if metadata_path.exists():
        with open(metadata_path, "r") as f:
            metadata = yaml.safe_load(f)
        return (metadata["window_size"], metadata["n_features"])
    else:
        return (config["data"]["window_size"], 30)  # Default 30 features


def benchmark_single_model(model, config, device, output_dir):
    """
    Comprehensive benchmark of a single model.

    Args:
        model: Model to benchmark
        config: Configuration dictionary
        device: Device to benchmark on
        output_dir: Output directory

    Returns:
        Benchmark results dictionary
    """
    print("\n" + "=" * 60)
    print("Single Model Benchmark")
    print("=" * 60)

    input_shape = get_input_shape(config)
    batch_sizes = config["benchmark"]["batch_sizes"]

    benchmark = PerformanceBenchmark(model, device)

    results = {}

    print("\n--- Inference Latency ---")
    latency_results = {}
    for batch_size in batch_sizes:
        print(f"\nBatch size: {batch_size}")
        latency = benchmark.benchmark_inference_latency(
            input_shape, batch_size=batch_size, warmup_runs=100, benchmark_runs=1000
        )
        latency_results[batch_size] = latency

    results["latency"] = latency_results

    print("\n--- Throughput ---")
    throughput_results = benchmark.benchmark_throughput(
        input_shape, batch_sizes=batch_sizes, duration_seconds=10.0
    )
    results["throughput"] = throughput_results

    print("\n--- Memory Usage ---")
    memory_results = {}
    for batch_size in batch_sizes:
        print(f"\nBatch size: {batch_size}")
        memory = benchmark.benchmark_memory_usage(input_shape, batch_size=batch_size)
        memory_results[batch_size] = memory

    results["memory"] = memory_results

    with open(output_dir / "benchmark_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nBenchmark results saved to {output_dir / 'benchmark_results.json'}")

    return results


def benchmark_cpu_vs_gpu(model, config, output_dir):
    """
    Compare CPU vs GPU performance.

    Args:
        model: Model to benchmark
        config: Configuration dictionary
        output_dir: Output directory

    Returns:
        Comparison results
    """
    print("\n" + "=" * 60)
    print("CPU vs GPU Benchmark")
    print("=" * 60)

    input_shape = get_input_shape(config)
    batch_size = 32

    results = compare_cpu_gpu_performance(
        model, input_shape, batch_size=batch_size, runs=100
    )

    with open(output_dir / "cpu_vs_gpu_results.json", "w") as f:
        json.dump(results, f, indent=2)

    if "speedup" in results:
        model_names = ["Model"]
        cpu_times = [results["cpu"]["mean_latency_ms"]]
        gpu_times = [results["gpu"]["mean_latency_ms"]]

        plot_speedup_comparison(
            model_names,
            cpu_times,
            gpu_times,
            save_path=output_dir / "cpu_vs_gpu_speedup.png",
        )

    print(f"\nResults saved to {output_dir}")

    return results


def benchmark_model_comparison(
    baseline_model, compressed_models, config, device, output_dir
):
    """
    Compare baseline vs compressed models.

    Args:
        baseline_model: Baseline model
        compressed_models: Dictionary of name -> compressed model
        config: Configuration dictionary
        device: Device to benchmark on
        output_dir: Output directory

    Returns:
        Comparison results
    """
    print("\n" + "=" * 60)
    print("Model Variants Comparison")
    print("=" * 60)

    input_shape = get_input_shape(config)
    batch_size = 32

    all_models = {"Baseline": baseline_model}
    all_models.update(compressed_models)

    results = compare_model_variants(
        all_models, input_shape, device=device, batch_size=batch_size
    )

    with open(output_dir / "model_comparison_results.json", "w") as f:
        json.dump(results, f, indent=2)

    model_names = list(all_models.keys())
    latencies = [results[name]["mean_latency_ms"] for name in model_names]

    print(f"\nResults saved to {output_dir}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Benchmark anomaly detection models")
    parser.add_argument(
        "--model", type=str, choices=["vae", "ganomaly"], help="Model type"
    )
    parser.add_argument("--checkpoint", type=str, help="Path to model checkpoint")
    parser.add_argument(
        "--compare", action="store_true", help="Compare multiple models"
    )
    parser.add_argument(
        "--baseline", type=str, help="Path to baseline model (for comparison)"
    )
    parser.add_argument(
        "--compressed",
        type=str,
        nargs="+",
        help="Paths to compressed models (for comparison)",
    )
    parser.add_argument(
        "--cpu-vs-gpu", action="store_true", help="Compare CPU vs GPU performance"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to configuration file",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory",
    )
    parser.add_argument(
        "--device", type=str, default=None, help="Device to benchmark on"
    )
    parser.add_argument(
        "--data-dir", type=str, default=None, help="Data directory for metadata"
    )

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

    if args.output_dir is None:
        if Path("config.yaml").exists():
            args.output_dir = "results/benchmarks/"  # Running from project root
        else:
            args.output_dir = "../results/benchmarks/"  # Running from experiments/

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    if args.device:
        device = args.device
    else:
        device = config["training"]["device"]

    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        device = "cpu"

    print(f"Using device: {device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    input_shape = get_input_shape(config)
    print(f"Input shape: {input_shape}")

    if args.compare:
        if not args.baseline or not args.compressed:
            print("Error: --baseline and --compressed required for comparison mode")
            return

        print(f"\nLoading baseline model from {args.baseline}...")
        if args.model == "vae":
            baseline_model = create_vae(input_shape, config)
        else:
            baseline_model = create_ganomaly(input_shape, config)

        checkpoint = torch.load(args.baseline, map_location=device, weights_only=False)
        baseline_model.load_state_dict(checkpoint["model_state_dict"])
        baseline_model = baseline_model.to(device)

        compressed_models = {}
        for i, compressed_path in enumerate(args.compressed):
            print(f"\nLoading compressed model {i+1} from {compressed_path}...")
            if args.model == "vae":
                model = create_vae(input_shape, config)
            else:
                model = create_ganomaly(input_shape, config)

            checkpoint = torch.load(
                compressed_path, map_location=device, weights_only=False
            )
            model.load_state_dict(checkpoint["model_state_dict"])
            model = model.to(device)

            name = Path(compressed_path).stem
            compressed_models[name] = model

        results = benchmark_model_comparison(
            baseline_model, compressed_models, config, device, output_dir
        )

    elif args.cpu_vs_gpu:
        if not args.checkpoint or not args.model:
            print("Error: --checkpoint and --model required for CPU vs GPU mode")
            return

        print(f"\nLoading model from {args.checkpoint}...")
        if args.model == "vae":
            model = create_vae(input_shape, config)
        else:
            model = create_ganomaly(input_shape, config)

        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])

        results = benchmark_cpu_vs_gpu(model, config, output_dir)

    else:
        if not args.checkpoint or not args.model:
            print("Error: --checkpoint and --model required")
            return

        print(f"\nLoading model from {args.checkpoint}...")
        if args.model == "vae":
            model = create_vae(input_shape, config)
        else:
            model = create_ganomaly(input_shape, config)

        checkpoint = torch.load(
            args.checkpoint, map_location=device, weights_only=False
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model = model.to(device)

        results = benchmark_single_model(model, config, device, output_dir)

    print("\n" + "=" * 60)
    print("Benchmarking completed!")
    print(f"Results saved to: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
