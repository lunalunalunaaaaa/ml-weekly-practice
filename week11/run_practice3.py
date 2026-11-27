"""实践三：比较尺度、邻居数如何改变 KNN 的邻居名单与投票。"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier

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


def plot_boundary(model, data, neighbor_rows):
    """只画标准化、k=7，沿用前两项实践的网格和坐标范围。"""
    gx, gy, grid = make_grid(data)
    # 每个网格点作为查询样本，由七个训练邻居投票决定背景颜色。
    prediction = model.predict(grid).reshape(gx.shape)
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.contourf(gx, gy, prediction, levels=[-0.5, 0.5, 1.5],
                colors=["#eaf3fa", "#fff0df"])
    ax.contour(gx, gy, prediction, levels=[0.5], colors="black", linewidths=1.3)
    for label, color in ((0, "#2878b5"), (1, "#e88524")):
        train_rows = data.train[data.y[data.train] == label]
        val_rows = data.val[data.y[data.val] == label]
        ax.scatter(data.X[train_rows, 0], data.X[train_rows, 1], s=25, color=color,
                   alpha=0.45, label=f"Train: true class {label}", zorder=3)
        ax.scatter(data.X[val_rows, 0], data.X[val_rows, 1], marker="^", s=65,
                   color=color, edgecolors="white", linewidths=0.5,
                   label=f"Validation: true class {label}", zorder=4)
    neighbors = data.X[neighbor_rows]
    ax.scatter(neighbors[:, 0], neighbors[:, 1], s=120, facecolors="none",
               edgecolors="black", linewidths=1.2, label="7 neighbors of row 107", zorder=5)
    point = data.X[SAMPLE_ROW]
    sample_prediction = int(model.predict(data.X[[SAMPLE_ROW]])[0])
    ax.scatter(*point, marker="*", s=240, color="#ffe15b", edgecolors="black",
               label=f"Row {SAMPLE_ROW} (true class {data.y[SAMPLE_ROW]})", zorder=6)
    ax.annotate(f"Row {SAMPLE_ROW}: predicted class {sample_prediction}",
                xy=point, xytext=(-175, -35),
                textcoords="offset points", arrowprops={"arrowstyle": "->"}, zorder=7)
    ax.set(title="KNN: standardized features, k=7 (uniform voting)",
           xlabel="Alcohol (standardized)", ylabel="Proline (standardized)",
           xlim=(gx.min(), gx.max()), ylim=(gy.min(), gy.max()))
    ax.grid(alpha=0.15)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "practice3_knn_boundary.png", dpi=200)
    plt.close(fig)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    data = prepare_data()
    row = SAMPLE_ROW

    # 第一步：准备三种配置。前两种只改变尺度，后两种只改变邻居数。
    configurations = [
        ("raw_k7", data.X_raw, 7, "raw"),
        ("standardized_k7", data.X, 7, "standardized"),
        ("standardized_k1", data.X, 1, "standardized"),
    ]
    metrics, neighbor_records = [], []
    predictions, details, models, neighbor_lists = {}, {}, {}, {}
    print(f"划分：训练 {len(data.train)} / 验证 {len(data.val)} / 测试 {len(data.test)}")
    print(f"第 {row} 行属于验证集，真实类别 = {data.y[row]}。邻居只从训练集选择，测试集保留。")
    for name, features, k, feature_space in configurations:
        # 第二步：fit 提供训练样本和标签；查询时使用与拟合相同尺度的特征。
        model = KNeighborsClassifier(
            n_neighbors=k, weights="uniform", metric="euclidean"
        )
        model.fit(features[data.train], data.y[data.train])
        models[name] = model

        # 第三步：距离和位置均按从近到远返回。位置是训练数组内的位置。
        distances, positions = model.kneighbors(features[[row]])
        neighbor_rows = data.train[positions[0]]  # 找回邻居在原始数据中的行号。
        neighbor_labels = data.y[neighbor_rows]
        neighbor_lists[name] = neighbor_rows
        votes = np.bincount(neighbor_labels, minlength=2)
        sample_prediction = int(model.predict(features[[row]])[0])
        print(f"\n{name}：原始行号 / 距离 / 真实类别")
        for rank, (original_row, distance, label) in enumerate(
            zip(neighbor_rows, distances[0], neighbor_labels), start=1
        ):
            print(f"  第 {rank} 近：{original_row} / {distance:.6f} / {label}")
            neighbor_records.append({
                "configuration": name, "feature_space": feature_space, "rank": rank,
                "original_row": int(original_row), "distance": float(distance),
                "true_label": int(label),
                "alcohol_raw": float(data.X_raw[original_row, 0]),
                "proline_raw": float(data.X_raw[original_row, 1]),
                "alcohol_used": float(features[original_row, 0]),
                "proline_used": float(features[original_row, 1]),
            })

        # 第四步：预测全部验证样本，和真实标签比较。验证标签不参与投票。
        y_pred = model.predict(features[data.val])
        predictions[name] = y_pred
        tn, fp, fn, tp = confusion_matrix(data.y[data.val], y_pred, labels=[0, 1]).ravel()
        f1 = float(f1_score(data.y[data.val], y_pred, pos_label=1, zero_division=0))
        metrics.append({
            "configuration": name, "feature_space": feature_space, "k": k,
            "weights": "uniform", "metric": "euclidean",
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "f1_positive": f1, "row107_votes0": int(votes[0]),
            "row107_votes1": int(votes[1]), "row107_prediction": sample_prediction,
        })
        details[name] = {
            "feature_space": feature_space, "k": k,
            "neighbor_original_rows": neighbor_rows.tolist(),
            "neighbor_labels": neighbor_labels.tolist(), "distances": distances[0].tolist(),
            "votes": votes.tolist(), "prediction": sample_prediction,
        }
        print(f"类别 0 有 {votes[0]} 票，类别 1 有 {votes[1]} 票；"
              f"第 {row} 行预测 = {sample_prediction}；验证正类 F1 = {f1:.6f}")

    # 第五步：保存可逐条核对的结果，再画标准化、k=7 的分类区域。
    save_csv("practice3_metrics.csv", metrics)
    save_csv("practice3_neighbors.csv", neighbor_records)
    validation_records = []
    for position, original_row in enumerate(data.val):
        record = {"original_row": int(original_row), "true_label": int(data.y[original_row])}
        for name in predictions:
            record[f"{name}_prediction"] = int(predictions[name][position])
        validation_records.append(record)
    save_csv("practice3_validation_predictions.csv", validation_records)
    (RESULTS_DIR / "practice3_observations.json").write_text(json.dumps({
        "sklearn_version": sklearn.__version__, "features": ["alcohol", "proline"],
        "label_mapping": {"class_1": 0, "class_2": 1},
        "weights": "uniform", "metric": "euclidean",
        "split_rows": {name: getattr(data, name).tolist() for name in ("train", "val", "test")},
        "scaler_mean": data.scaler.mean_.tolist(), "scaler_scale": data.scaler.scale_.tolist(),
        "sample": {"original_row": row, "true_label": int(data.y[row]),
                   "raw_features": data.X_raw[row].tolist(),
                   "standardized_features": data.X[row].tolist()},
        "configurations": details,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    plot_boundary(models["standardized_k7"], data, neighbor_lists["standardized_k7"])
    print(f"\n结果保存到：{RESULTS_DIR}")


if __name__ == "__main__":
    main()
