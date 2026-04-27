# Triton Inference Server — CT Segmentation

Deploy the SegResNet model as a production inference service using NVIDIA Triton.

## Prerequisites

- Docker with NVIDIA runtime (`nvidia` in `docker info Runtimes`)
- ONNX model at `models/exported/ct-seg_segresnet.onnx`
- Python package: `pip install tritonclient[grpc]`

## Start Server

```bash
cd projects/ct-segmentation/inference
docker compose up -d
```

Wait ~10 seconds for model load, then verify:

```bash
curl http://localhost:8000/v2/health/ready
# → {"ready": true}

curl http://localhost:8000/v2/models/ct-seg-segresnet
# → {"name":"ct-seg-segresnet","versions":["1"],"platform":"onnxruntime_onnx",...}
```

## Run Inference

```bash
# Single inference + output verification vs local ORT
python triton_client.py

# With benchmark (50 runs)
python triton_client.py --benchmark

# Custom server address
python triton_client.py --url <host>:8001
```

## Expected Output

```
[Health] Server live / ready / model 'ct-seg-segresnet' loaded
[Single] Latency: ~270 ms  Output: (1, 3, 96, 96, 96)
[Verify] Triton vs ORT max diff: ~2e-04  → PASS
[Benchmark] avg: 266.7 ms  (4.9x vs ORT CPU baseline 1319 ms)
```

## Ports

| Port | Protocol | Use |
|------|----------|-----|
| 8000 | HTTP | REST API, health check |
| 8001 | gRPC | Inference (used by triton_client.py) |
| 8002 | HTTP | Prometheus metrics |

## Hardware Notes

**GTX 1080 Ti (Pascal SM 6.1)**:
- ONNX Runtime CUDA EP: supported → used automatically
- TensorRT backend: NOT supported (requires Volta SM 7.0+)
- Benchmark result: 266.7 ms/patch (gRPC, includes Docker WSL2 network overhead)

**RTX 20xx+ (Turing SM 7.0+)**:  
Add to `config.pbtxt` for TensorRT acceleration:
```
optimization { execution_accelerators {
  gpu_execution_accelerator { name: "tensorrt"
    parameters { key: "precision_mode" value: "FP16" }
  }
}}
```

## Stop Server

```bash
docker compose down
```
