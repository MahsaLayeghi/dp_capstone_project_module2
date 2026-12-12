# Capstone Module 2 — Benchmark Inference

Reuse the Module 1 classifier and benchmark its inference speed on CPU and a real NVIDIA T4 GPU.

## Layout

```
model.py       given — same SmallCNN
data.py        given — same subset loader
benchmark.py   YOU fill in bench_inference()
artifacts/     model.pt (created on the first run)
tests/         given
```

## Quickstart

```bash
./run.sh                   # benchmarks CPU + GPU, saves results.json
./test.sh                  # pytest
nvidia-smi
cat results.json | python -m json.tool
```

## Analysis (~200 words)

| Batch size | CPU latency (ms/batch) | T4 latency (ms/batch) | CPU throughput (images/s) | T4 throughput (images/s) |
|---:|---:|---:|---:|---:|
| 1 | 0.611 | 0.380 | 1,636.2 | 2,629.6 |
| 16 | 2.499 | 0.395 | 6,402.0 | 40,528.5 |
| 64 | 7.124 | 0.548 | 8,983.4 | 116,854.8 |
| 256 | 37.193 | 1.951 | 6,882.9 | 131,216.5 |

The T4 led at every tested batch size. GPU throughput was 1.6× CPU throughput at batch 1, 6.3× at 16, 13.0× at 64, and 19.1× at 256. From batch 1 to 16, GPU latency rose by only 0.015 ms. Larger batches let the GPU process more images in parallel and spread kernel launch costs across more images.

At batch 256, GPU latency reached 1.951 ms and throughput peaked at 131,216.5 images/s. CPU throughput peaked at batch 64, then fell at 256. These measurements average 20 timed passes per configuration in one run. System load and clock speeds can vary between runs. Repeating the benchmark would show how consistently the speedups and CPU peak hold.

CUDA operations run asynchronously. I called torch.cuda.synchronize() before starting each timer so earlier GPU work had finished, and again before stopping it so the measurement included the full forward pass.

TensorRT could fuse adjacent layers to reduce kernel launches and intermediate memory writes. Kernel auto-tuning could select faster implementations for each batch size. INT8 quantization could further reduce memory traffic and speed up inference on the T4. I would repeat the benchmark and check validation accuracy to measure the trade-off.
