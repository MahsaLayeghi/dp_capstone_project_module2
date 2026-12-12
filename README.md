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

The T4 was faster at every batch size, with a clear lead at batch 16. Increasing the GPU batch from one image to 16 raised latency by only 0.015 ms. At batch 16, the GPU processed 6.3 times as many images per second as the CPU. Batching gives the GPU more images to process in parallel and spreads the cost of launching each operation across those images.

At batch 256, the GPU took longer to finish a batch but reached its highest throughput, 131,216.5 images/s. CPU throughput peaked at batch 64 and then fell. Even after that drop, the CPU processed 4.2 times as many images per second at batch 256 as at batch 1.

CUDA operations run asynchronously. I called torch.cuda.synchronize() before starting each timer so earlier GPU work had finished, and again before stopping it so the measurement included the full forward pass.

TensorRT could fuse adjacent layers to reduce kernel launches and intermediate memory writes. Kernel auto-tuning could select faster implementations for each batch size. INT8 quantization could further reduce memory traffic and speed up inference on the T4. I would repeat the benchmark and check validation accuracy to measure the trade-off.
