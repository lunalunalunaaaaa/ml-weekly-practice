"""实践二：比较线性 SVM 与 RBF SVM 的边界、分数和验证表现。"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.svm import SVC

if __package__:
    from .data import SAMPLE_ROW, make_grid, prepare_data
else:
    from data import SAMPLE_ROW, make_grid, prepare_data


RESULTS_DIR = Path(__file__).resolve().parent / "results"


def save_csv(filename, records):
    with (RESULTS_DIR / filename).open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def grid_scores(model, grid, shape):
    """分批计算网格分数，避免当前 macOS 数值库的大批量矩阵乘法警告。"""
    return np.concatenate([
        model.decision_function(grid[start:start + 200])
        for start in range(0, len(grid), 200)
    ]).reshape(shape)


def plot_boundary(name, model, data, mesh, logistic):
    """使用公共坐标范围；线性模型画间隔，RBF 模型画弯曲的零分数线。"""
    gx, gy, grid = mesh
    scores = grid_scores(model, grid, gx.shape)
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.contourf(
        gx, gy, (scores > 0).astype(int), levels=[-0.5, 0.5, 1.5],
        colors=["#eaf3fa", "#fff0df"], alpha=0.7,
    )
    levels = [-1, 0, 1] if name == "linear" else [0]
    lines = ax.contour(
        gx, gy, scores, levels=levels, colors="black",
        linestyles=["--", "-", "--"] if name == "linear" else ["-"],
        linewidths=1.4,
    )
    ax.clabel(lines, fmt=lambda value: f"f={value:g}", fontsize=9)

    for label, color in ((0, "#2878b5"), (1, "#e88524")):
        train_rows = data.train[data.y[data.train] == label]
        val_rows = data.val[data.y[data.val] == label]
        ax.scatter(data.X[train_rows, 0], data.X[train_rows, 1], color=color,
                   s=25, alpha=0.45, label=f"Train: true class {label}", zorder=3)
        ax.scatter(data.X[val_rows, 0], data.X[val_rows, 1], color=color,
                   marker="^", s=65, edgecolors="white", linewidths=0.5,
                   label=f"Validation: true class {label}", zorder=4)

    # support_vectors_ 是训练样本，空心圈用来标明哪些训练点影响边界。
    support = model.support_vectors_
    ax.scatter(support[:, 0], support[:, 1], s=110, facecolors="none",
               edgecolors="black", linewidths=1, label="Support vectors (train)", zorder=5)
    point = data.X[SAMPLE_ROW]
    sample_score = float(model.decision_function(data.X[[SAMPLE_ROW]])[0])
    ax.scatter(*point, marker="*", s=240, color="#ffe15b", edgecolors="black",
               linewidths=1, label=f"Row {SAMPLE_ROW} (true class 0)", zorder=6)
    ax.annotate(f"Row {SAMPLE_ROW}: f={sample_score:.3f}", xy=point,
                xytext=(-150, -25), textcoords="offset points",
                arrowprops={"arrowstyle": "->"}, zorder=7)

    handles, _ = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color="black", label="SVM boundary: f=0"))
    if name == "linear":
        # 与实践一同样的数据和参数拟合逻辑回归，用作边界对照；无需先运行实践一。
        lr_scores = grid_scores(logistic, grid, gx.shape)
        ax.contour(gx, gy, lr_scores, levels=[0], colors="#999999",
                   linestyles=":", linewidths=1.8)
        handles.extend([
            Line2D([], [], color="black", linestyle="--", label="SVM margins: f=+/-1"),
            Line2D([], [], color="#999999", linestyle=":", label="Logistic boundary: p=0.5"),
        ])
    title = "Linear SVM (C=1)" if name == "linear" else "RBF SVM (C=1, gamma=0.5)"
    ax.set(title=title, xlabel="Alcohol (standardized)", ylabel="Proline (standardized)",
           xlim=(gx.min(), gx.max()), ylim=(gy.min(), gy.max()))
    ax.grid(alpha=0.15)
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.16),
              ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"practice2_{name}_boundary.png", dpi=200)
    plt.close(fig)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    data = prepare_data()
    row = SAMPLE_ROW
    mesh = make_grid(data)

    # 第一步：两种 SVM 使用完全相同的训练数据和 C；换核以后重新 fit。
    linear = SVC(kernel="linear", C=1.0)
    linear.fit(data.X[data.train], data.y[data.train])
    rbf = SVC(kernel="rbf", C=1.0, gamma=0.5)
    rbf.fit(data.X[data.train], data.y[data.train])
    models = {"linear": linear, "rbf": rbf}

    # 只为第一张图重现实践一的逻辑回归边界，不读取或改写实践一结果。
    logistic = LogisticRegression(max_iter=1000)
    logistic.fit(data.X[data.train], data.y[data.train])

    print(f"划分：训练 {len(data.train)} / 验证 {len(data.val)} / 测试 {len(data.test)}")
    print(f"第 {row} 行属于验证集，真实类别 = {data.y[row]}；测试集保留。")
    print("SVM 决策分数不是概率，本实践按分数所在一侧分类。")
    metrics, support_records, observations = [], [], {}
    scores, predictions = {}, {}
    for name, model in models.items():
        # 第二步：获取决策分数和预测类别，比较整个验证集的正类 F1。
        scores[name] = model.decision_function(data.X[data.val])
        predictions[name] = model.predict(data.X[data.val])
        sample_score = float(model.decision_function(data.X[[row]])[0])
        sample_prediction = int(model.predict(data.X[[row]])[0])
        tn, fp, fn, tp = confusion_matrix(
            data.y[data.val], predictions[name], labels=[0, 1]
        ).ravel()
        f1 = float(f1_score(data.y[data.val], predictions[name], pos_label=1, zero_division=0))
        metrics.append({
            "model": name, "C": model.C, "gamma": 0.5 if name == "rbf" else "",
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "f1_positive": f1, "support_count": len(model.support_),
            "row107_score": sample_score, "row107_prediction": sample_prediction,
        })
        print(f"\n{name}：第 {row} 行分数 = {sample_score:.6f}，预测 = {sample_prediction}；"
              f"验证 F1 = {f1:.6f}，支持向量 {len(model.support_)} 个")

        # support_ 是传入 fit 的训练数组内的位置，需映射回原始行号。
        support_rows = data.train[model.support_]
        support_scores = model.decision_function(model.support_vectors_)
        for original_row, point, score, coefficient in zip(
            support_rows, model.support_vectors_, support_scores, model.dual_coef_[0]
        ):
            support_records.append({
                "model": name, "original_row": int(original_row),
                "true_label": int(data.y[original_row]),
                "alcohol_standardized": float(point[0]),
                "proline_standardized": float(point[1]),
                "decision_score": float(score), "dual_coefficient": float(coefficient),
            })
        observations[name] = {
            "classes": model.classes_.tolist(), "intercept": float(model.intercept_[0]),
            "support_original_rows": support_rows.tolist(),
            "support_count_by_class": model.n_support_.tolist(),
            "row107_score": sample_score, "row107_prediction": sample_prediction,
        }
        if name == "linear":
            weights = model.coef_[0]
            observations[name].update({
                "weights": weights.tolist(),
                "boundary_to_margin_distance": float(1 / np.linalg.norm(weights)),
                "total_margin_width": float(2 / np.linalg.norm(weights)),
            })
        # 第三步：画决策边界。两张图复用同一网格、坐标范围和样本颜色。
        plot_boundary(name, model, data, mesh, logistic)

    changed = data.val[predictions["linear"] != predictions["rbf"]]
    print(f"\n两种模型预测不同的原始行号：{changed.tolist()}")
    save_csv("practice2_metrics.csv", metrics)
    save_csv("practice2_support_vectors.csv", support_records)
    save_csv("practice2_validation_predictions.csv", [
        {"original_row": int(original_row), "true_label": int(data.y[original_row]),
         "linear_score": float(scores["linear"][position]),
         "linear_prediction": int(predictions["linear"][position]),
         "rbf_score": float(scores["rbf"][position]),
         "rbf_prediction": int(predictions["rbf"][position])}
        for position, original_row in enumerate(data.val)
    ])
    (RESULTS_DIR / "practice2_observations.json").write_text(json.dumps({
        "sklearn_version": sklearn.__version__, "C": 1.0, "rbf_gamma": 0.5,
        "features": ["alcohol", "proline"],
        "label_mapping": {"class_1": 0, "class_2": 1},
        "split_rows": {name: getattr(data, name).tolist() for name in ("train", "val", "test")},
        "scaler_mean": data.scaler.mean_.tolist(), "scaler_scale": data.scaler.scale_.tolist(),
        "sample": {"original_row": row, "true_label": int(data.y[row]),
                   "standardized_features": data.X[row].tolist()},
        "models": observations, "changed_prediction_rows": changed.tolist(),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"结果保存到：{RESULTS_DIR}")


if __name__ == "__main__":
    main()
