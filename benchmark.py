"""Benchmark inference speed of the Capstone Module 1 classifier.

Fill in bench_inference(). main() will call it for every device + batch size
and write results.json.

Run:  ./run.sh
"""
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from data import load_data
from model import SmallCNN


CHECKPOINT = Path("artifacts/model.pt")
BATCH_SIZES = [1, 16, 64, 256]
N_WARMUP = 3
N_REPEATS = 20


def load_or_train_fallback():
    """Load the Module 1 checkpoint if present; otherwise train a quick 1-epoch stand-in with the same architecture.

    Inference speed depends on the architecture, not the trained weights, so the stand-in gives the same timings.
    """
    model = SmallCNN()
    if CHECKPOINT.exists():
        model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
        print(f"Loaded checkpoint from {CHECKPOINT}")
    else:
        print("No Module 1 checkpoint found — training a quick 1-epoch stand-in model (same SmallCNN; speed depends on the architecture, not the weights).")
        X_train, y_train, _, _ = load_data()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        crit = nn.CrossEntropyLoss()
        from torch.utils.data import TensorDataset, DataLoader
        loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64, shuffle=True)
        model.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(); crit(model(x), y).backward(); opt.step()
        model = model.cpu()
        CHECKPOINT.parent.mkdir(exist_ok=True)
        torch.save(model.state_dict(), CHECKPOINT)
    model.eval()
    return model


def bench_inference(model, device: str, batch_size: int, n_warmup: int, n_repeats: int):
    """Return the MEAN forward-pass latency in ms for `batch_size` on `device`.
    """
    # TODO: implement
    #raise NotImplementedError("implement bench_inference()")

    x = torch.randn(batch_size, 1, 28, 28, device=device)
    total_seconds = 0.0

    with torch.no_grad():
        for _ in range(n_warmup):
            model(x)

        for _ in range(n_repeats):
            if device == "cuda":
                torch.cuda.synchronize()

            start = time.perf_counter()
            model(x)

            if device == "cuda":
                torch.cuda.synchronize()

            total_seconds += time.perf_counter() - start

    return (total_seconds / n_repeats) * 1000


def throughput_per_second(mean_ms: float, batch_size: int) -> float:
    return batch_size / (mean_ms / 1000.0)


def main():
    _ = load_or_train_fallback()
    cuda_available = torch.cuda.is_available()
    print(f"CUDA available: {cuda_available}")

    rows = []
    devices = ["cpu"] + (["cuda"] if cuda_available else [])
    for device in devices:
        model = SmallCNN()
        model.load_state_dict(torch.load(CHECKPOINT, map_location=device, weights_only=True))
        model.eval().to(device)
        for bs in BATCH_SIZES:
            ms = bench_inference(model, device, bs, N_WARMUP, N_REPEATS)
            tp = throughput_per_second(ms, bs)
            rows.append({
                "device": device,
                "batch_size": bs,
                "mean_latency_ms": round(ms, 3),
                "throughput_img_s": round(tp, 1),
            })

    print(f"\n{'device':>7} {'batch':>6} {'mean_ms':>10} {'img/s':>12}")
    for r in rows:
        print(f"{r['device']:>7} {r['batch_size']:>6d} {r['mean_latency_ms']:>10.3f} {r['throughput_img_s']:>12.1f}")

    with open("results.json", "w") as f:
        json.dump({"cuda_available": cuda_available, "rows": rows, "batch_sizes": BATCH_SIZES}, f, indent=2)
    print("\nSaved results.json")


if __name__ == "__main__":
    main()
