# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：Holoscan ReporterOp — 收集推論結果，列印發現，計算整體效能指標

import statistics

import torch
from holoscan.core import Operator, OperatorSpec

LABELS_14 = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
    "Mass", "Nodule", "Pneumonia", "Pneumothorax",
    "Consolidation", "Edema", "Emphysema", "Fibrosis",
    "Pleural Thickening", "Hernia",
]

THRESHOLD = 0.5   # sigmoid 閾值：>0.5 視為陽性


class ReporterOp(Operator):
    """
    結果彙整 Operator：收集每幀推論結果，pipeline 結束後輸出統計摘要。

    Parameters
    ----------
    fragment  : Holoscan Application fragment
    n_warmup  : int
        前 n_warmup 幀不計入統計（warmup 暖機）
    verbose   : bool
        True = 每幀印出 Top-3 發現；False = 只印最終統計

    Input ports
    -----------
    result : dict{"logits": Tensor, "heatmap": Tensor,
                  "latency_ms": float, "idx": int, "path": str}

    Examples
    --------
    >>> reporter = ReporterOp(app, name="reporter", n_warmup=10, verbose=False)
    >>> reporter.summary()   # pipeline 結束後呼叫
    """

    def __init__(self, fragment, *args,
                 n_warmup: int = 10,
                 verbose: bool = False,
                 **kwargs):
        self.n_warmup   = n_warmup
        self.verbose    = verbose
        self._latencies: list[float] = []
        self._n_frames  = 0
        super().__init__(fragment, *args, **kwargs)

    def setup(self, spec: OperatorSpec):
        spec.input("result")

    def compute(self, op_input, op_output, context):
        """接收結果，warmup 後計入延遲統計，選擇性印出發現。"""
        data = op_input.receive("result")
        idx  = data["idx"]

        # warmup 期間跳過統計
        if idx >= self.n_warmup:
            self._latencies.append(data["latency_ms"])

        self._n_frames += 1

        if self.verbose:
            self._print_findings(data)

    def _print_findings(self, data: dict) -> None:
        """印出 Top-3 陽性發現（sigmoid 機率最高的三項）。"""
        probs  = torch.sigmoid(data["logits"][0]).cpu()     # (14,)
        top3_idx = probs.argsort(descending=True)[:3]

        findings = [(LABELS_14[i], probs[i].item()) for i in top3_idx]
        positives = [(l, p) for l, p in findings if p >= THRESHOLD]

        print(f"  [{data['idx']:04d}] {data['path']}")
        if positives:
            for label, prob in positives:
                print(f"         + {label:<20s} {prob:.3f}")
        else:
            print("         (no findings above threshold)")

    def summary(self) -> dict:
        """
        計算並印出整體效能統計，回傳結果 dict。

        Returns
        -------
        dict{avg_ms, p50_ms, p95_ms, fps, n_measured}
        """
        if not self._latencies:
            print("[ReporterOp] No measurements (all frames in warmup?)")
            return {}

        avg = statistics.mean(self._latencies)
        p50 = statistics.median(self._latencies)
        p95 = sorted(self._latencies)[int(len(self._latencies) * 0.95)]
        fps = 1000.0 / avg

        print("\n" + "=" * 50)
        print("  Holoscan ViT Benchmark Summary")
        print("=" * 50)
        print(f"  Frames measured  : {len(self._latencies)} "
              f"(+{self.n_warmup} warmup = {self._n_frames} total)")
        print(f"  avg latency (TRT): {avg:.2f} ms")
        print(f"  p50 latency      : {p50:.2f} ms")
        print(f"  p95 latency      : {p95:.2f} ms")
        print(f"  TRT FPS          : {fps:.0f}")
        print("=" * 50)

        return {
            "avg_ms":     round(avg, 2),
            "p50_ms":     round(p50, 2),
            "p95_ms":     round(p95, 2),
            "fps":        round(fps, 1),
            "n_measured": len(self._latencies),
        }
