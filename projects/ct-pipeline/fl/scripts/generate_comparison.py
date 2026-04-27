"""
generate_comparison.py
直接使用從 pod log 提取的 Dice metrics 產生比較圖。

資料來源：
  Job A (c1c0b03e): site-1, Strategy A, 5ep x 20 rounds
  Job B (67c529df): site-1, Strategy B, 1ep x 100 rounds
  Centralized:      run3, SegResNet init_filters=8, epoch 79 best
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# ── 集中式基準 ────────────────────────────────────────────────────────────────
CENTRALIZED = {
    "mean_dice":  0.7382,
    "liver_dice": 0.9313,
    "tumor_dice": 0.5450,
}

# ── Job A 數據（site-1 驗證，每 round 一筆）────────────────────────────────
JOB_A = [
    # round, mean,   liver,  tumor
    (0,  0.0017, 0.0001, 0.0033),
    (1,  0.0025, 0.0000, 0.0050),
    (2,  0.0034, 0.0000, 0.0067),
    (3,  0.0039, 0.0000, 0.0078),
    (4,  0.0041, 0.0003, 0.0080),
    (5,  0.0757, 0.1428, 0.0087),
    (6,  0.2373, 0.4664, 0.0082),
    (7,  0.3074, 0.6073, 0.0075),
    (8,  0.2480, 0.4872, 0.0089),
    (9,  0.3210, 0.6316, 0.0103),
    (10, 0.3403, 0.6671, 0.0134),
    (11, 0.3521, 0.6831, 0.0212),
    (12, 0.3267, 0.6275, 0.0258),
    (13, 0.3211, 0.6053, 0.0369),
    (14, 0.3553, 0.6614, 0.0491),
    (15, 0.3806, 0.6877, 0.0735),
    (16, 0.3974, 0.7131, 0.0817),
    (17, 0.4165, 0.7356, 0.0974),
    (18, 0.4346, 0.7644, 0.1048),
    (19, 0.4115, 0.6987, 0.1244),
]

# ── Job B 數據（site-1 驗證，每 round 一筆）────────────────────────────────
JOB_B = [
    (0,  0.0021, 0.0003, 0.0038),
    (1,  0.0878, 0.1748, 0.0009),
    (2,  0.1376, 0.2746, 0.0005),
    (3,  0.1766, 0.3521, 0.0010),
    (4,  0.1525, 0.3044, 0.0006),
    (5,  0.1731, 0.3458, 0.0003),
    (6,  0.1846, 0.3689, 0.0004),
    (7,  0.1673, 0.3344, 0.0001),
    (8,  0.1899, 0.3781, 0.0017),
    (9,  0.1691, 0.3355, 0.0026),
    (10, 0.2039, 0.3857, 0.0221),
    (11, 0.1814, 0.3585, 0.0043),
    (12, 0.2163, 0.4114, 0.0213),
    (13, 0.2375, 0.4533, 0.0218),
    (14, 0.1908, 0.3641, 0.0176),
    (15, 0.2117, 0.3965, 0.0269),
    (16, 0.2023, 0.3807, 0.0239),
    (17, 0.1968, 0.3684, 0.0251),
    (18, 0.2141, 0.3894, 0.0387),
    (19, 0.2260, 0.4230, 0.0290),
    (20, 0.2239, 0.4186, 0.0291),
    (21, 0.2238, 0.4144, 0.0333),
    (22, 0.1959, 0.3584, 0.0334),
    (23, 0.2383, 0.4298, 0.0468),
    (24, 0.2488, 0.4509, 0.0468),
    (25, 0.2630, 0.4752, 0.0508),
    (26, 0.2242, 0.4123, 0.0360),
    (27, 0.2397, 0.4391, 0.0403),
    (28, 0.1990, 0.3599, 0.0381),
    (29, 0.2564, 0.4575, 0.0553),
    (30, 0.2425, 0.4345, 0.0506),
    (31, 0.2435, 0.4412, 0.0458),
    (32, 0.2406, 0.4213, 0.0599),
    (33, 0.2524, 0.4620, 0.0428),
    (34, 0.2727, 0.4896, 0.0557),
    (35, 0.3024, 0.5482, 0.0566),
    (36, 0.2705, 0.4849, 0.0561),
    (37, 0.2896, 0.5082, 0.0711),
    (38, 0.2265, 0.4075, 0.0455),
    (39, 0.2470, 0.4440, 0.0500),
    (40, 0.2824, 0.5001, 0.0647),
    (41, 0.2920, 0.5120, 0.0720),
    (42, 0.2992, 0.5060, 0.0924),
    (43, 0.3015, 0.5369, 0.0661),
    (44, 0.2879, 0.4799, 0.0959),
    (45, 0.2944, 0.5149, 0.0739),
    (46, 0.2725, 0.4492, 0.0957),
    (47, 0.3068, 0.5423, 0.0713),
    (48, 0.3009, 0.5229, 0.0788),
    (49, 0.2724, 0.4983, 0.0466),
    (50, 0.3174, 0.5621, 0.0727),
    (51, 0.3040, 0.5255, 0.0826),
    (52, 0.3289, 0.5676, 0.0902),
    (53, 0.3469, 0.5831, 0.1106),
    (54, 0.2612, 0.4793, 0.0431),
    (55, 0.3082, 0.5397, 0.0767),
    (56, 0.3644, 0.6279, 0.1008),
    (57, 0.3157, 0.5458, 0.0857),
    (58, 0.2999, 0.5222, 0.0775),
    (59, 0.3479, 0.5850, 0.1109),
    (60, 0.3573, 0.6093, 0.1054),
    (61, 0.3173, 0.5577, 0.0769),
    (62, 0.2815, 0.5011, 0.0620),
    (63, 0.3565, 0.5933, 0.1197),
    (64, 0.3604, 0.5956, 0.1251),
    (65, 0.3283, 0.5756, 0.0809),
    (66, 0.3664, 0.6400, 0.0927),
    (67, 0.3277, 0.5827, 0.0728),
    (68, 0.3254, 0.5453, 0.1054),
    (69, 0.3533, 0.6051, 0.1016),
    (70, 0.3407, 0.5798, 0.1015),
    (71, 0.4146, 0.6735, 0.1557),
    (72, 0.3867, 0.6341, 0.1392),
    (73, 0.2930, 0.5233, 0.0627),
    (74, 0.3777, 0.6558, 0.0996),
    (75, 0.3832, 0.6405, 0.1258),
    (76, 0.3977, 0.6314, 0.1641),
    (77, 0.3671, 0.5996, 0.1346),
    (78, 0.3526, 0.6142, 0.0909),
    (79, 0.3679, 0.6399, 0.0959),
    (80, 0.3490, 0.6043, 0.0936),
    (81, 0.3854, 0.6426, 0.1281),
    (82, 0.3902, 0.6773, 0.1031),
    (83, 0.3803, 0.6540, 0.1065),
    (84, 0.4092, 0.6953, 0.1231),
    (85, 0.3324, 0.5799, 0.0849),
    (86, 0.3981, 0.6613, 0.1350),
    (87, 0.4135, 0.6816, 0.1454),
    (88, 0.4175, 0.7103, 0.1246),
    (89, 0.4071, 0.7119, 0.1023),
    (90, 0.3627, 0.6400, 0.0853),
    (91, 0.3638, 0.5948, 0.1328),
    (92, 0.4310, 0.7217, 0.1403),
    (93, 0.4663, 0.7691, 0.1636),
    (94, 0.4136, 0.6927, 0.1345),
    (95, 0.4484, 0.7261, 0.1706),
    (96, 0.4129, 0.6820, 0.1437),
    (97, 0.4341, 0.7240, 0.1441),
    (98, 0.3870, 0.6458, 0.1282),
    (99, 0.4472, 0.7550, 0.1395),
]


def smooth(vals, w=5):
    """Simple moving average smoothing."""
    if len(vals) < w:
        return vals
    return [np.mean(vals[max(0, i - w + 1):i + 1]) for i in range(len(vals))]


def main():
    out_dir = Path(__file__).parent.parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "fl_ab_comparison.png"

    # --- 解析資料 ---
    a_rounds  = [r[0] for r in JOB_A]
    a_mean    = [r[1] for r in JOB_A]
    a_liver   = [r[2] for r in JOB_A]
    a_tumor   = [r[3] for r in JOB_A]
    # FL-A X 軸：等效 epoch = round × local_epochs(5)
    a_x = [r * 5 for r in a_rounds]

    b_rounds  = [r[0] for r in JOB_B]
    b_mean    = [r[1] for r in JOB_B]
    b_liver   = [r[2] for r in JOB_B]
    b_tumor   = [r[3] for r in JOB_B]
    # FL-B X 軸：等效 epoch = round × local_epochs(1)
    b_x = [r * 1 for r in b_rounds]

    # --- 繪圖 ---
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    fig.suptitle(
        "Federated Learning: Strategy A vs B vs Centralized\n"
        "CT Liver & Tumor Segmentation (SegResNet, Task03_Liver, site-1 validation)\n"
        "A: local_epochs=5 × 20 rounds   |   B: local_epochs=1 × 100 rounds   |   X: equiv full-dataset epochs",
        fontsize=10, fontweight="bold",
    )

    cfg = [
        ("Mean Dice",  a_mean,  b_mean,  CENTRALIZED["mean_dice"]),
        ("Liver Dice", a_liver, b_liver, CENTRALIZED["liver_dice"]),
        ("Tumor Dice", a_tumor, b_tumor, CENTRALIZED["tumor_dice"]),
    ]

    for ax, (title, av, bv, cv) in zip(axes, cfg):
        # 原始曲線（淡色）
        ax.plot(a_x, av, color="steelblue", alpha=0.25, linewidth=1)
        ax.plot(b_x, bv, color="darkorange", alpha=0.25, linewidth=1)
        # 平滑曲線
        ax.plot(a_x, smooth(av, 3), color="steelblue", linewidth=2.2,
                label=f"FL-A (5ep×20r, final={av[-1]:.4f})")
        ax.plot(b_x, smooth(bv, 5), color="darkorange", linewidth=2.2,
                label=f"FL-B (1ep×100r, final={bv[-1]:.4f})")
        # 終點標記
        ax.scatter([a_x[-1]], [av[-1]], color="steelblue", s=80, zorder=6)
        ax.scatter([b_x[-1]], [bv[-1]], color="darkorange", s=80, zorder=6)
        # 集中式基準
        ax.axhline(cv, color="gray", linestyle="--", linewidth=1.8,
                   label=f"Centralized ({cv:.4f})")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Equivalent Full-Dataset Epochs")
        ax.set_ylabel("Dice Score")
        ax.set_ylim(0, 1.0)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"比較圖已儲存：{out_path}")

    # --- 數值摘要 ---
    print("\n" + "=" * 72)
    print("  FL-A vs FL-B vs Centralized — 最終 Round 數值摘要（site-1）")
    print("=" * 72)
    print(f"  {'Metric':<14} {'Centralized':>12} {'FL-A final':>12} {'Gap-A':>8} {'FL-B final':>12} {'Gap-B':>8}")
    print(f"  {'-'*14} {'-'*12} {'-'*12} {'-'*8} {'-'*12} {'-'*8}")
    for label, av_list, bv_list, cv in [
        ("Mean Dice",  a_mean,  b_mean,  CENTRALIZED["mean_dice"]),
        ("Liver Dice", a_liver, b_liver, CENTRALIZED["liver_dice"]),
        ("Tumor Dice", a_tumor, b_tumor, CENTRALIZED["tumor_dice"]),
    ]:
        af, bf = av_list[-1], bv_list[-1]
        print(f"  {label:<14} {cv:>12.4f} {af:>12.4f} {af-cv:>+8.4f} {bf:>12.4f} {bf-cv:>+8.4f}")
    print("=" * 72)
    print("\n  Gap 為負值代表 FL 尚未追上集中式基準。")
    print("  集中式基準：run3, SegResNet init_filters=8, epoch 79 best.")


if __name__ == "__main__":
    main()
