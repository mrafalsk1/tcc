import torch
import torch.nn as nn
import time
import numpy as np
from typing import Dict, List, Tuple, Optional
import psutil
import os


class PerformanceBenchmark:
    """
    Comprehensive performance benchmarking for models.
    """

    def __init__(self, model: nn.Module, device: str = "cuda"):
        """
        Initialize benchmark.

        Args:
            model: Model to benchmark
            device: Device to run on ('cuda' or 'cpu')
        """
        self.model = model.to(device)
        self.device = device
        self.model.eval()

    def benchmark_inference_latency(
        self,
        input_shape: Tuple,
        batch_size: int = 1,
        warmup_runs: int = 100,
        benchmark_runs: int = 1000,
    ) -> Dict[str, float]:
        """
        Benchmark inference latency.

        Args:
            input_shape: Shape of input tensor (without batch dimension)
            batch_size: Batch size
            warmup_runs: Number of warmup iterations
            benchmark_runs: Number of benchmark iterations

        Returns:
            Dictionary with latency statistics
        """
        print(f"\nBenchmarking inference latency on {self.device}...")
        print(f"Input shape: {(batch_size,) + input_shape}")
        print(f"Warmup runs: {warmup_runs}, Benchmark runs: {benchmark_runs}")

        dummy_input = torch.randn(batch_size, *input_shape).to(self.device)

        print("Warming up...")
        with torch.no_grad():
            for _ in range(warmup_runs):
                _ = self.model(dummy_input)

        if self.device == "cuda":
            torch.cuda.synchronize()

        print("Benchmarking...")
        latencies = []

        with torch.no_grad():
            for _ in range(benchmark_runs):
                start_time = time.time()
                _ = self.model(dummy_input)

                if self.device == "cuda":
                    torch.cuda.synchronize()

                end_time = time.time()
                latencies.append((end_time - start_time) * 1000)

        latencies = np.array(latencies)

        results = {
            "mean_latency_ms": np.mean(latencies),
            "std_latency_ms": np.std(latencies),
            "min_latency_ms": np.min(latencies),
            "max_latency_ms": np.max(latencies),
            "median_latency_ms": np.median(latencies),
            "p95_latency_ms": np.percentile(latencies, 95),
            "p99_latency_ms": np.percentile(latencies, 99),
        }

        self._print_latency_results(results)
        return results

    def benchmark_throughput(
        self,
        input_shape: Tuple,
        batch_sizes: List[int] = [1, 16, 32, 64, 128],
        duration_seconds: float = 10.0,
    ) -> Dict[int, float]:
        """
        Benchmark throughput at different batch sizes.

        Args:
            input_shape: Shape of input tensor (without batch dimension)
            batch_sizes: List of batch sizes to test
            duration_seconds: Duration to run each test

        Returns:
            Dictionary mapping batch_size to throughput (samples/second)
        """
        print(f"\nBenchmarking throughput on {self.device}...")

        results = {}

        for batch_size in batch_sizes:
            print(f"\nBatch size: {batch_size}")

            dummy_input = torch.randn(batch_size, *input_shape).to(self.device)

            with torch.no_grad():
                for _ in range(10):
                    _ = self.model(dummy_input)

            if self.device == "cuda":
                torch.cuda.synchronize()

            start_time = time.time()
            num_samples = 0

            with torch.no_grad():
                while time.time() - start_time < duration_seconds:
                    _ = self.model(dummy_input)
                    num_samples += batch_size

            if self.device == "cuda":
                torch.cuda.synchronize()

            elapsed_time = time.time() - start_time
            throughput = num_samples / elapsed_time

            results[batch_size] = throughput
            print(f"  Throughput: {throughput:.2f} samples/second")

        return results

    def benchmark_memory_usage(
        self, input_shape: Tuple, batch_size: int = 1
    ) -> Dict[str, float]:
        """
        Benchmark memory usage.

        Args:
            input_shape: Shape of input tensor (without batch dimension)
            batch_size: Batch size

        Returns:
            Dictionary with memory statistics
        """
        print(f"\nBenchmarking memory usage on {self.device}...")

        if self.device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            dummy_input = torch.randn(batch_size, *input_shape).to(self.device)

            with torch.no_grad():
                _ = self.model(dummy_input)

            allocated = torch.cuda.memory_allocated() / 1024**2
            reserved = torch.cuda.memory_reserved() / 1024**2
            peak = torch.cuda.max_memory_allocated() / 1024**2

            results = {
                "allocated_mb": allocated,
                "reserved_mb": reserved,
                "peak_mb": peak,
            }

            print(f"  Allocated: {allocated:.2f} MB")
            print(f"  Reserved: {reserved:.2f} MB")
            print(f"  Peak: {peak:.2f} MB")

        else:
            process = psutil.Process(os.getpid())
            mem_before = process.memory_info().rss / 1024**2

            dummy_input = torch.randn(batch_size, *input_shape)

            with torch.no_grad():
                _ = self.model(dummy_input)

            mem_after = process.memory_info().rss / 1024**2
            mem_used = mem_after - mem_before

            results = {
                "memory_used_mb": mem_used,
            }

            print(f"  Memory used: {mem_used:.2f} MB")

        return results

    def _print_latency_results(self, results: Dict[str, float]):
        """Print latency results in a formatted way."""
        print("\nLatency Results:")
        print(f"  Mean:   {results['mean_latency_ms']:.3f} ms")
        print(f"  Std:    {results['std_latency_ms']:.3f} ms")
        print(f"  Median: {results['median_latency_ms']:.3f} ms")
        print(f"  Min:    {results['min_latency_ms']:.3f} ms")
        print(f"  Max:    {results['max_latency_ms']:.3f} ms")
        print(f"  P95:    {results['p95_latency_ms']:.3f} ms")
        print(f"  P99:    {results['p99_latency_ms']:.3f} ms")


def compare_cpu_gpu_performance(
    model: nn.Module, input_shape: Tuple, batch_size: int = 32, runs: int = 100
) -> Dict[str, Dict]:
    """
    Compare model performance on CPU vs GPU.

    Args:
        model: Model to benchmark
        input_shape: Input shape (without batch dimension)
        batch_size: Batch size
        runs: Number of runs

    Returns:
        Dictionary with CPU and GPU results
    """
    print("\n" + "=" * 60)
    print("CPU vs GPU Performance Comparison")
    print("=" * 60)

    results = {}

    print("\n--- CPU Benchmark ---")
    cpu_model = model.to("cpu")
    cpu_benchmark = PerformanceBenchmark(cpu_model, "cpu")
    cpu_latency = cpu_benchmark.benchmark_inference_latency(
        input_shape, batch_size, warmup_runs=10, benchmark_runs=runs
    )
    results["cpu"] = cpu_latency

    if torch.cuda.is_available():
        print("\n--- GPU Benchmark ---")
        gpu_model = model.to("cuda")
        gpu_benchmark = PerformanceBenchmark(gpu_model, "cuda")
        gpu_latency = gpu_benchmark.benchmark_inference_latency(
            input_shape, batch_size, warmup_runs=100, benchmark_runs=runs
        )
        results["gpu"] = gpu_latency

        speedup = cpu_latency["mean_latency_ms"] / gpu_latency["mean_latency_ms"]

        print("\n" + "=" * 60)
        print("Speedup Analysis")
        print("=" * 60)
        print(f"CPU mean latency: {cpu_latency['mean_latency_ms']:.3f} ms")
        print(f"GPU mean latency: {gpu_latency['mean_latency_ms']:.3f} ms")
        print(f"Speedup: {speedup:.2f}x")
        print("=" * 60)

        results["speedup"] = speedup
    else:
        print("\nGPU not available, skipping GPU benchmark")

    return results


def compare_model_variants(
    models: Dict[str, nn.Module],
    input_shape: Tuple,
    device: str = "cuda",
    batch_size: int = 32,
) -> Dict[str, Dict]:
    """
    Compare performance of multiple model variants.

    Args:
        models: Dictionary of model_name -> model
        input_shape: Input shape (without batch dimension)
        device: Device to benchmark on
        batch_size: Batch size

    Returns:
        Dictionary of model_name -> results
    """
    print("\n" + "=" * 60)
    print("Model Variants Comparison")
    print("=" * 60)

    all_results = {}

    for name, model in models.items():
        print(f"\n--- {name} ---")
        benchmark = PerformanceBenchmark(model, device)
        latency = benchmark.benchmark_inference_latency(
            input_shape, batch_size, warmup_runs=100, benchmark_runs=1000
        )
        all_results[name] = latency

    print("\n" + "=" * 60)
    print("Comparison Summary")
    print("=" * 60)
    print(f"{'Model':<20} {'Mean Latency (ms)':<20} {'Throughput (samples/s)':<25}")
    print("-" * 60)

    for name, results in all_results.items():
        mean_latency = results["mean_latency_ms"]
        throughput = (batch_size / mean_latency) * 1000
        print(f"{name:<20} {mean_latency:>8.3f}           {throughput:>10.2f}")

    print("=" * 60)

    return all_results


class TrainingBenchmark:
    """
    Benchmark training performance.
    """

    def __init__(self, model: nn.Module, device: str = "cuda"):
        """
        Initialize training benchmark.

        Args:
            model: Model to benchmark
            device: Device to train on
        """
        self.model = model.to(device)
        self.device = device

    def benchmark_epoch_time(
        self,
        dataloader: torch.utils.data.DataLoader,
        optimizer: torch.optim.Optimizer,
        num_epochs: int = 1,
    ) -> Dict[str, float]:
        """
        Benchmark training time per epoch.

        Args:
            dataloader: Training data loader
            optimizer: Optimizer
            num_epochs: Number of epochs to benchmark

        Returns:
            Dictionary with timing statistics
        """
        print(f"\nBenchmarking training time on {self.device}...")

        self.model.train()
        epoch_times = []

        for epoch in range(num_epochs):
            start_time = time.time()

            for batch_data, _ in dataloader:
                batch_data = batch_data.to(self.device)

                optimizer.zero_grad()
                losses = self.model.compute_loss(batch_data)
                loss = losses["total_loss"] if isinstance(losses, dict) else losses
                loss.backward()
                optimizer.step()

            if self.device == "cuda":
                torch.cuda.synchronize()

            epoch_time = time.time() - start_time
            epoch_times.append(epoch_time)

            print(f"Epoch {epoch+1}/{num_epochs}: {epoch_time:.2f} seconds")

        results = {
            "mean_epoch_time": np.mean(epoch_times),
            "std_epoch_time": np.std(epoch_times),
            "total_time": np.sum(epoch_times),
        }

        print(f"\nMean epoch time: {results['mean_epoch_time']:.2f} seconds")

        return results


if __name__ == "__main__":
    import sys

    sys.path.append("..")
    import yaml
    from models.vae import create_vae

    with open("../config.yaml", "r") as f:
        config = yaml.safe_load(f)

    input_shape = (100, 25)
    model = create_vae(input_shape, config)

    benchmark = PerformanceBenchmark(
        model, "cuda" if torch.cuda.is_available() else "cpu"
    )
    latency_results = benchmark.benchmark_inference_latency(
        input_shape, batch_size=32, warmup_runs=10, benchmark_runs=100
    )

    throughput_results = benchmark.benchmark_throughput(
        input_shape, batch_sizes=[1, 16, 32], duration_seconds=5.0
    )

    memory_results = benchmark.benchmark_memory_usage(input_shape, batch_size=32)
