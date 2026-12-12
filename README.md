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

> Replace this section with your analysis. Include:
>
> 1. Your actual CPU vs GPU numbers from `results.json`.
> 2. At which batch size does the GPU pull decisively ahead? What happens to latency and to throughput as the batch grows, and why?
> 3. Why is `torch.cuda.synchronize()` necessary for correct GPU timing?
> 4. Speculate: what would TensorRT (layer fusion, INT8 quantisation, kernel auto-tuning) add on top of what you measured here?
