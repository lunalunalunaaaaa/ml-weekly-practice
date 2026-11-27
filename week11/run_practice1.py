"""实践一：训练一次逻辑回归，比较 0.5、0.3 两个分类阈值。"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 只保存图片，不需要弹出窗口。
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score

if __package__:
    from .data import SAMPLE_ROW, make_grid, prepare_data
else:
    from data import SAMPLE_ROW, make_grid, prepare_data


RESULTS_DIR = Path(__file__).resolve().parent / "results"
THRESHOLDS = (0.5, 0.3)


def save_csv(filename, records):
    with (RESULTS_DIR / filename).open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def plot_boundaries(model, data, positive_column, sample_probability):
    """网格点 → 正类概率 → 画出概率恰好为 0.3、0.5 的位置。"""
    gx, gy, grid = make_grid(data)
    # 每批 200 个坐标，避免当前 macOS 数值库对大批量矩阵乘法产生警告。
    # 分批只改变计算批量；仍使用同一个已训练模型预测全部网格点。
    p_grid = np.concatenate([
        model.predict_proba(grid[start:start + 200])[:, positive_column]
        for start in range(0, len(grid), 200)
    ]).reshape(gx.shape)

    fig, ax = plt.subplots(figsize=(9, 6))
    lines = ax.contour(
        gx, gy, p_grid, levels=[0.3, 0.5],
        colors=["#a23cb4", "#222222"], linestyles=["--", "-"], linewidths=1.8,
    )
    ax.clabel(lines, fmt={0.3: "p=0.3", 0.5: "p=0.5"}, fontsize=10)
    for label, color in ((0, "#2878b5"), (1, "#e88524")):
        rows = data.val[data.y[data.val] == label]
        ax.scatter(
            data.X[rows, 0], data.X[rows, 1], s=55, color=color,
            edgecolors="white", linewidths=0.6, label=f"Validation: true class {label}",
            zorder=3,
        )

    point = data.X[SAMPLE_ROW]
    ax.scatter(*point, s=240, facecolors="none", edgecolors="black", linewidths=1.7,
               label=f"Row {SAMPLE_ROW} (true class {data.y[SAMPLE_ROW]})", zorder=4)
    ax.annotate(
        f"Row {SAMPLE_ROW}: p={sample_probability:.3f}", xy=point,
        xytext=(-150, -20), textcoords="offset points",
        arrowprops={"arrowstyle": "->", "color": "black"}, zorder=5,
    )
    # 图例同时解释样本颜色、实线和虚线；图片用英文避免中文字体依赖。
    handles, _ = ax.get_legend_handles_labels()
    handles += [
        Line2D([], [], color="#222222", label="Threshold 0.5"),
        Line2D([], [], color="#a23cb4", linestyle="--", label="Threshold 0.3"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=9)
    ax.set(
        xlabel="Alcohol (standardized)", ylabel="Proline (standardized)",
        title="Logistic regression: same model, two thresholds",
        xlim=(gx.min(), gx.max()), ylim=(gy.min(), gy.max()),
    )
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "practice1_boundaries.png", dpi=200)
    plt.close(fig)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    data = prepare_data()
    row = SAMPLE_ROW

    # 第一步：只训练一次。阈值不参与 fit，后面改变阈值时不重新训练。
    model = LogisticRegression(max_iter=1000)
    model.fit(data.X[data.train], data.y[data.train])

    # 第二步：先核对概率列的类别顺序，再取类别 1 对应的列。
    positive_column = int(np.flatnonzero(model.classes_ == 1)[0])
    score = float(model.decision_function(data.X[[row]])[0])
    p_manual = float(1 / (1 + np.exp(-score)))
    p_model = float(model.predict_proba(data.X[[row]])[0, positive_column])
    np.testing.assert_allclose(p_manual, p_model, rtol=1e-12, atol=1e-12)

    print(f"划分：训练 {len(data.train)} / 验证 {len(data.val)} / 测试 {len(data.test)}")
    print("测试集保留，本实践不计算测试指标。")
    print(f"classes_ = {model.classes_}，类别 1 对应概率数组的第 {positive_column} 列（从 0 开始）")
    print(f"原始第 {row} 行：真实类别 = {data.y[row]}，属于验证集")
    print(f"decision_function 分数：{score:.6f}")
    print(f"sigmoid 手算正类概率：{p_manual:.6f}")
    print(f"predict_proba 正类概率：{p_model:.6f}")

    # 第三步：验证集概率只算一次，再分别用两个门槛给类别。
    p_val = model.predict_proba(data.X[data.val])[:, positive_column]
    metrics = []
    predictions = {}
    for threshold in THRESHOLDS:
        y_pred = (p_val >= threshold).astype(int)
        predictions[threshold] = y_pred
        tn, fp, fn, tp = confusion_matrix(
            data.y[data.val], y_pred, labels=[0, 1]
        ).ravel()
        sample_prediction = int(p_model >= threshold)
        record = {
            "threshold": threshold,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "f1_positive": float(f1_score(data.y[data.val], y_pred, pos_label=1,
                                          zero_division=0)),
            "row107_prediction": sample_prediction,
        }
        metrics.append(record)
        print(
            f"\n阈值 {threshold}：第 {row} 行预测 = {sample_prediction}；"
            f"TN={tn}, FP={fp}, FN={fn}, TP={tp}；正类 F1={record['f1_positive']:.6f}"
        )

    save_csv("practice1_metrics.csv", metrics)
    save_csv("practice1_validation_predictions.csv", [
        {
            "original_row": int(original_row), "true_label": int(data.y[original_row]),
            "probability_class1": float(p_val[position]),
            "prediction_t05": int(predictions[0.5][position]),
            "prediction_t03": int(predictions[0.3][position]),
        }
        for position, original_row in enumerate(data.val)
    ])

    # 保存参数、划分和示例读数，便于对照公式以及复核原始行号。
    observations = {
        "sklearn_version": sklearn.__version__,
        "features": ["alcohol", "proline"],
        "label_mapping": {"class_1": 0, "class_2": 1},
        "split_rows": {name: getattr(data, name).tolist() for name in ("train", "val", "test")},
        "scaler_mean": data.scaler.mean_.tolist(),
        "scaler_scale": data.scaler.scale_.tolist(),
        "classes": model.classes_.tolist(),
        "weights": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]),
        "sample": {
            "original_row": row, "true_label": int(data.y[row]),
            "raw_features": data.X_raw[row].tolist(),
            "standardized_features": data.X[row].tolist(),
            "score": score, "probability_manual": p_manual, "probability_model": p_model,
        },
    }
    (RESULTS_DIR / "practice1_observations.json").write_text(
        json.dumps(observations, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    plot_boundaries(model, data, positive_column, p_model)
    print(f"\n结果保存到：{RESULTS_DIR}")


if __name__ == "__main__":
    main()
