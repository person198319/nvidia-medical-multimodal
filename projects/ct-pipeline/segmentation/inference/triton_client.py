# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：透過 gRPC 呼叫 Triton Inference Server 執行 CT 分割推論，並執行 benchmark
#
# 前置條件：
#   1. Triton server 已啟動：docker compose up -d
#   2. 安裝 client SDK：pip install tritonclient[grpc]
#
# 執行範例：
#   python triton_client.py                        # 單次推論 + 輸出驗證
#   python triton_client.py --benchmark            # 加跑 50 次 benchmark
#   python triton_client.py --url localhost:8001   # 自訂 server 位址

import argparse
import time
from pathlib import Path

import numpy as np

try:
    import tritonclient.grpc as grpcclient
    from tritonclient.utils import InferenceServerException
except ImportError:
    raise SystemExit(
        "tritonclient not installed.\n"
        "Run: pip install tritonclient[grpc]"
    )

# 模型名稱與 server 預設位址
MODEL_NAME   = "ct-seg-segresnet"
DEFAULT_URL  = "localhost:8001"
INPUT_SHAPE  = (1, 1, 96, 96, 96)   # (B, C, D, H, W)
OUTPUT_SHAPE = (1, 3, 96, 96, 96)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Server 健康檢查
# ─────────────────────────────────────────────────────────────────────────────

def check_server(client: grpcclient.InferenceServerClient) -> None:
    """
    確認 Triton server 與目標模型均已就緒。

    Parameters
    ----------
    client : grpcclient.InferenceServerClient
        已連線的 Triton gRPC client

    Raises
    ------
    SystemExit
        Server 未就緒或模型未載入時退出

    Example
    -------
    >>> client = grpcclient.InferenceServerClient("localhost:8001")
    >>> check_server(client)
    """
    if not client.is_server_live():
        raise SystemExit("Triton server is not live. Is the container running?")
    if not client.is_server_ready():
        raise SystemExit("Triton server is not ready yet. Please wait and retry.")
    if not client.is_model_ready(MODEL_NAME):
        raise SystemExit(
            f"Model '{MODEL_NAME}' is not ready. "
            f"Check model repository and config.pbtxt."
        )
    print(f"  [Health] Server live / ready / model '{MODEL_NAME}' loaded")


# ─────────────────────────────────────────────────────────────────────────────
# 2. 單次推論
# ─────────────────────────────────────────────────────────────────────────────

def run_inference(
    client: grpcclient.InferenceServerClient,
    input_data: np.ndarray,
) -> np.ndarray:
    """
    透過 gRPC 送出單一 patch 推論請求，回傳 logits。

    Parameters
    ----------
    client : grpcclient.InferenceServerClient
        已連線的 Triton gRPC client
    input_data : np.ndarray
        shape (1, 1, 96, 96, 96)，dtype float32

    Returns
    -------
    np.ndarray
        shape (1, 3, 96, 96, 96)，未經 softmax 的 logits

    Example
    -------
    >>> dummy = np.zeros((1, 1, 96, 96, 96), dtype=np.float32)
    >>> output = run_inference(client, dummy)
    >>> print(output.shape)   # (1, 3, 96, 96, 96)
    """
    # 建立 input tensor
    inputs = [
        grpcclient.InferInput("input", input_data.shape, "FP32")
    ]
    inputs[0].set_data_from_numpy(input_data)

    # 指定 output
    outputs = [
        grpcclient.InferRequestedOutput("output")
    ]

    result = client.infer(
        model_name=MODEL_NAME,
        inputs=inputs,
        outputs=outputs,
    )
    return result.as_numpy("output")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Benchmark
# ─────────────────────────────────────────────────────────────────────────────

def benchmark_triton(
    client: grpcclient.InferenceServerClient,
    n_runs: int = 50,
) -> float:
    """
    執行 Triton 推論 benchmark，回傳平均推論時間（毫秒）。

    包含 warm-up 5 次（不計入統計），之後計時 n_runs 次。
    測量的是 gRPC 端到端延遲（含序列化、網路、推論、反序列化）。

    Parameters
    ----------
    client : grpcclient.InferenceServerClient
        已連線的 Triton gRPC client
    n_runs : int
        計時次數，預設 50

    Returns
    -------
    float
        平均推論時間（毫秒）

    Example
    -------
    >>> avg_ms = benchmark_triton(client, n_runs=50)
    >>> print(f"Triton gRPC avg: {avg_ms:.1f} ms")
    """
    dummy = np.random.randn(*INPUT_SHAPE).astype(np.float32)

    # Warm-up
    for _ in range(5):
        run_inference(client, dummy)

    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        run_inference(client, dummy)
        times.append((time.perf_counter() - t0) * 1000)

    avg_ms = float(np.mean(times))
    std_ms = float(np.std(times))
    min_ms = float(np.min(times))
    max_ms = float(np.max(times))

    print(f"  [Benchmark] {n_runs} runs (warm-up 5)")
    print(f"  [Benchmark] avg : {avg_ms:.1f} ms")
    print(f"  [Benchmark] std : {std_ms:.1f} ms")
    print(f"  [Benchmark] min : {min_ms:.1f} ms  /  max : {max_ms:.1f} ms")

    return avg_ms


# ─────────────────────────────────────────────────────────────────────────────
# 4. 輸出驗證（與本地 ONNX Runtime 比對）
# ─────────────────────────────────────────────────────────────────────────────

def verify_against_onnx(
    client: grpcclient.InferenceServerClient,
    onnx_path: Path,
    rtol: float = 1e-3,
    atol: float = 1e-3,
) -> bool:
    """
    將 Triton 輸出與本地 ONNX Runtime 輸出比對，驗證數值一致性。

    Parameters
    ----------
    client : grpcclient.InferenceServerClient
        已連線的 Triton gRPC client
    onnx_path : Path
        本地 .onnx 模型路徑（用於 OnnxRuntime 比對）
    rtol, atol : float
        數值容忍度

    Returns
    -------
    bool
        兩者輸出差異在容忍範圍內回傳 True

    Example
    -------
    >>> ok = verify_against_onnx(client, Path("models/exported/ct-seg.onnx"))
    """
    try:
        import onnxruntime as ort
    except ImportError:
        print("  [Verify] onnxruntime not installed, skipping local comparison")
        return True

    # 固定隨機種子確保相同輸入
    np.random.seed(42)
    dummy = np.random.randn(*INPUT_SHAPE).astype(np.float32)

    # Triton 推論
    triton_out = run_inference(client, dummy)

    # 本地 ORT 推論
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"input": dummy})[0]

    match    = np.allclose(triton_out, ort_out, rtol=rtol, atol=atol)
    max_diff = np.abs(triton_out - ort_out).max()
    mean_diff = np.abs(triton_out - ort_out).mean()

    print(f"  [Verify] Triton vs ORT  max diff : {max_diff:.2e}")
    print(f"  [Verify] Triton vs ORT mean diff : {mean_diff:.2e}")
    print(f"  [Verify] rtol={rtol}, atol={atol} → {'PASS' if match else 'FAIL'}")

    return match


# ─────────────────────────────────────────────────────────────────────────────
# 5. 主流程
# ─────────────────────────────────────────────────────────────────────────────

def main():
    """
    Triton 推論主流程：
    server 健康確認 → 單次推論 → 輸出驗證（vs ORT）→ （可選）benchmark
    """
    parser = argparse.ArgumentParser(
        description="CT Segmentation Triton gRPC Client",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--url",
        type=str,
        default=DEFAULT_URL,
        help="Triton gRPC server address (host:port)",
    )
    parser.add_argument(
        "--onnx",
        type=Path,
        default=Path("D:/claude/nvidia-medical-stack/models/exported/ct-seg_segresnet.onnx"),
        help="Local ONNX model path for output verification",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run inference benchmark (50 runs)",
    )
    parser.add_argument(
        "--n-runs",
        type=int,
        default=50,
        help="Number of benchmark runs",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  CT Segmentation — Triton gRPC Client")
    print("=" * 60)
    print(f"\n  Server : {args.url}")
    print(f"  Model  : {MODEL_NAME}")

    # ── 連線 ──────────────────────────────────────────────
    try:
        client = grpcclient.InferenceServerClient(url=args.url, verbose=False)
    except Exception as e:
        raise SystemExit(f"Failed to connect to Triton server at {args.url}: {e}")

    # ── 健康確認 ──────────────────────────────────────────
    print("\n[1/3] Server health check")
    check_server(client)

    # ── 單次推論 ──────────────────────────────────────────
    print("\n[2/3] Single inference")
    dummy = np.zeros(INPUT_SHAPE, dtype=np.float32)
    t0 = time.perf_counter()
    output = run_inference(client, dummy)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    print(f"  Input  shape : {dummy.shape}")
    print(f"  Output shape : {output.shape}")
    print(f"  Latency      : {elapsed_ms:.1f} ms")
    print(f"  Output range : [{output.min():.4f}, {output.max():.4f}]  (pre-softmax logits)")

    # ── 輸出驗證 ──────────────────────────────────────────
    if args.onnx.exists():
        print("\n[3/3] Output verification (Triton vs local ORT)")
        verify_against_onnx(client, args.onnx)
    else:
        print(f"\n[3/3] Skipped (ONNX not found at {args.onnx})")

    # ── Benchmark ────────────────────────────────────────
    if args.benchmark:
        print("\n[Benchmark] Triton gRPC inference speed")
        triton_avg = benchmark_triton(client, n_runs=args.n_runs)
        ort_baseline = 1318.9
        speedup = ort_baseline / triton_avg
        print(f"\n  ORT CPU baseline   : {ort_baseline:.1f} ms")
        print(f"  Triton gRPC avg    : {triton_avg:.1f} ms")
        print(f"  Speedup            : {speedup:.1f}x")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
