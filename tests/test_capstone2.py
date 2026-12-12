"""Grading tests for Capstone Module 2."""
import json
import os
import shutil
import subprocess
import sys

import pytest
import torch

# The grader benchmarks a separate copy of your project, so your own results.json
# (the numbers your README quotes) is never overwritten. Timings change on every run.
GRADER_DIR = "/tmp/capstone2_grader"


def _run_fresh():
    if os.path.exists(GRADER_DIR):
        shutil.rmtree(GRADER_DIR)
    shutil.copytree(
        ".", GRADER_DIR,
        ignore=shutil.ignore_patterns(".venv", ".git", "__pycache__", ".pytest_cache", "results.json"),
    )
    return subprocess.run(
        [sys.executable, "benchmark.py"],
        cwd=GRADER_DIR, capture_output=True, text=True, timeout=280,
    )


def _load():
    path = os.path.join(GRADER_DIR, "results.json")
    if not os.path.exists(path):
        result = _run_fresh()
        assert result.returncode == 0, f"benchmark.py failed:\n{result.stderr[-1500:]}"
    with open(path) as f:
        return json.load(f)


def test_benchmark_runs():
    result = _run_fresh()
    assert result.returncode == 0, f"benchmark.py failed:\n{result.stderr[-1500:]}"
    assert os.path.exists(os.path.join(GRADER_DIR, "results.json"))


def test_every_device_and_batch_size_recorded():
    r = _load()
    assert set(r["batch_sizes"]) == {1, 16, 64, 256}
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    recorded = {(row["device"], row["batch_size"]) for row in r["rows"]}
    missing = [(d, bs) for d in devices for bs in r["batch_sizes"] if (d, bs) not in recorded]
    assert not missing, f"No row for these (device, batch size) combinations: {missing}"


def test_latency_and_throughput_positive():
    r = _load()
    for row in r["rows"]:
        assert row["mean_latency_ms"] > 0, row
        assert row["throughput_img_s"] > 0, row


def test_throughput_math_consistent():
    r = _load()
    for row in r["rows"]:
        expected = row["batch_size"] / (row["mean_latency_ms"] / 1000.0)
        assert abs(row["throughput_img_s"] - expected) / expected < 0.05, (
            f"throughput inconsistent for row {row}: expected {expected:.1f}"
        )


def test_cpu_throughput_grows_with_batch():
    r = _load()
    cpu_rows = sorted(
        [row for row in r["rows"] if row["device"] == "cpu"],
        key=lambda x: x["batch_size"],
    )
    tps = [row["throughput_img_s"] for row in cpu_rows]
    assert tps[-1] > tps[0], f"CPU throughput at batch 256 is not higher than at batch 1: {tps}"


def test_gpu_benchmarked_when_available():
    if not torch.cuda.is_available():
        pytest.skip("No GPU in this environment.")
    r = _load()
    assert r["cuda_available"] is True, "This machine has a GPU, but results.json says cuda_available is false."
    gpu_rows = [row for row in r["rows"] if row["device"] == "cuda"]
    assert len(gpu_rows) == len(r["batch_sizes"]), (
        "CUDA is available but not every batch size was benchmarked on GPU."
    )
    for row in gpu_rows:
        assert row["mean_latency_ms"] > 0


def test_bench_inference_follows_timing_rules(monkeypatch):
    import benchmark
    from model import SmallCNN

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SmallCNN().eval().to(device)
    passes = []
    model.register_forward_pre_hook(
        lambda module, inputs: passes.append((torch.is_grad_enabled(), inputs[0].device.type, inputs[0].shape[0]))
    )
    syncs = []
    if device == "cuda":
        real_sync = torch.cuda.synchronize

        def counting_sync(*args, **kwargs):
            syncs.append(1)
            return real_sync(*args, **kwargs)

        monkeypatch.setattr(torch.cuda, "synchronize", counting_sync)

    n_warmup, n_repeats = 3, 5
    ms = benchmark.bench_inference(model, device, 8, n_warmup, n_repeats)

    assert ms > 0, "bench_inference() should return a positive mean latency in ms."
    assert len(passes) == n_warmup + n_repeats, (
        f"Expected {n_warmup} warmup + {n_repeats} timed forward passes, got {len(passes)}."
    )
    assert not any(grad for grad, _, _ in passes), "Run every forward pass inside torch.no_grad()."
    assert all(dev == device for _, dev, _ in passes), f"Create the input tensor on {device}."
    assert all(bs == 8 for _, _, bs in passes), "Use a batch of exactly batch_size images."
    if device == "cuda":
        assert len(syncs) >= 2 * n_repeats, (
            f"torch.cuda.synchronize() was called {len(syncs)} times for {n_repeats} timed repeats. "
            "Call it before starting AND before stopping the timer on every repeat, or GPU times "
            "only measure the kernel launch."
        )
