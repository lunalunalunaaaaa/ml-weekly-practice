"""沿用第十一周 Wine 数据，比较单树与提升树。请从 main() 开始阅读。"""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier, export_text

# 支持从仓库根目录用 -m 运行，也支持直接运行这个文件。
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from week11.data import SAMPLE_ROW, prepare_data


RESULTS_DIR = Path(__file__).resolve().parent / "results"
FEATURE_NAMES = ["alcohol", "proline"]


def save_csv(filename, records):
    """将字典列表保存为表格，utf-8-sig 方便表格软件读取中文。"""
    with (RESULTS_DIR / filename).open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def describe_path(tree, X_train, y_train, sample):
    """沿第 107 行实际经过的分支，写出问题和叶子里的训练样本数。"""
    rules = tree.tree_
    node = 0
    lines = []
    while rules.children_left[node] != rules.children_right[node]:
        feature = rules.feature[node]
        threshold = rules.threshold[node]
        go_left = sample[feature] <= threshold
        answer = "是，走左支" if go_left else "否，走右支"
        lines.append(
            f"{FEATURE_NAMES[feature]} = {sample[feature]:g}，"
            f"是否 <= {threshold:.6f}？{answer}。"
        )
        node = rules.children_left[node] if go_left else rules.children_right[node]

    # 统计真正落入这个叶子的训练样本，避免混淆样本计数与类别比例。
    labels = y_train[tree.apply(X_train) == node]
    counts = np.bincount(labels, minlength=2)
    probability = counts[1] / counts.sum()
    model_probability = tree.predict_proba(sample.reshape(1, -1))[0, 1]
    np.testing.assert_allclose(probability, model_probability)
    lines.append(f"到达叶子 {node}：类别 0 有 {counts[0]} 份，类别 1 有 {counts[1]} 份。")
    lines.append(f"正类概率 = {counts[1]}/{counts.sum()} = {probability:.6f}。")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-depth", action="store_true", help="选做：比较深度 2 和 5")
    args = parser.parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 复用上周的原始行号和划分；这周用 X_raw，不用标准化后的 X。
    data = prepare_data()
    X_train, y_train = data.X_raw[data.train], data.y[data.train]
    X_val, y_val = data.X_raw[data.val], data.y[data.val]
    row = SAMPLE_ROW  # 原始数据中从 0 开始的行号，不是验证集内的位置。
    sample_position = np.flatnonzero(data.val == row).item()
    sample = data.X_raw[[row]]  # 双括号保留二维形状：(1, 2)。
    print(f"训练 {len(y_train)} / 验证 {len(y_val)} / 测试 {len(data.test)}；测试集保留。")
    print(f"第 {row} 行：特征 {sample[0]}，真实标签 {data.y[row]}。")

    # 2. 单棵分类树：训练、打印规则、手动核对叶子概率。
    tree = DecisionTreeClassifier(max_depth=2, random_state=42)
    tree.fit(X_train, y_train)
    print("\n单树学到的规则：")
    rules = export_text(tree, feature_names=FEATURE_NAMES)
    print(rules)
    path = describe_path(tree, X_train, y_train, sample[0])
    print(path)
    (RESULTS_DIR / "tree_rules.txt").write_text(rules, encoding="utf-8")
    (RESULTS_DIR / "sample_path.txt").write_text(path + "\n", encoding="utf-8")
    comparison = [{
        "model": "单棵决策树（深度2）",
        "sample_probability_class1": float(tree.predict_proba(sample)[0, 1]),
        "sample_prediction": int(tree.predict(sample)[0]),
        "validation_f1": float(f1_score(y_val, tree.predict(X_val), zero_division=0)),
    }]

    # 3. 提升树：训练 20 棵只分叉一次的小树，分数修正乘以学习率再相加。
    boost = GradientBoostingClassifier(
        n_estimators=20, max_depth=1, learning_rate=0.1, random_state=42
    )
    boost.fit(X_train, y_train)
    assert boost.classes_.tolist() == [0, 1]
    for n_trees, probabilities in enumerate(boost.staged_predict_proba(X_val), start=1):
        if n_trees in (1, 5, 20):
            predictions = boost.classes_[probabilities.argmax(axis=1)]
            comparison.append({
                "model": f"提升树第{n_trees}轮",
                "sample_probability_class1": float(probabilities[sample_position, 1]),
                "sample_prediction": int(predictions[sample_position]),
                "validation_f1": float(f1_score(y_val, predictions, zero_division=0)),
            })
    save_csv("comparison.csv", comparison)
    print("\n模型                      第107行正类概率1 111   预测类别    验证F1")
    for record in comparison:
        print(f"{record['model']:<22} {record['sample_probability_class1']:.6f}"
              f"          {record['sample_prediction']}        {record['validation_f1']:.6f}")

    # 4. 跟踪同一条验证样本的每轮计算：初始分数 + 学习率 × 各棵树输出。
    initial_probability = y_train.mean()
    score = float(np.log(initial_probability / (1 - initial_probability)))
    trace = []
    staged_scores = boost.staged_decision_function(sample)
    staged_probabilities = boost.staged_predict_proba(sample)
    for stage, small_tree in enumerate(boost.estimators_[:, 0], start=1):
        correction = float(small_tree.predict(sample)[0])
        old_score = score
        score += boost.learning_rate * correction
        probability = float(1 / (1 + np.exp(-score)))
        # 核对手动累加和模型在这一轮的实际输出。
        np.testing.assert_allclose(score, next(staged_scores).item(), atol=1e-12)
        np.testing.assert_allclose(probability, next(staged_probabilities)[0, 1], atol=1e-12)
        trace.append({
            "round": stage, "score_before": old_score,
            "tree_output": correction, "learning_rate": boost.learning_rate,
            "score_after": score, "probability_class1": probability,
        })
    save_csv("boost_sample_trace.csv", trace)
    first = trace[0]
    print(f"\n初始正类概率：{initial_probability:.6f}")
    print(f"第一轮分数：{first['score_before']:.6f} + {boost.learning_rate}"
          f" × {first['tree_output']:.6f} = {first['score_after']:.6f}")
    print(f"第一轮 sigmoid 概率：{first['probability_class1']:.6f}")

    # 5. 选做：只改变单树深度，比较训练和验证 F1。
    if args.compare_depth:
        depth_results = []
        for depth in (2, 5):
            model = DecisionTreeClassifier(max_depth=depth, random_state=42)
            model.fit(X_train, y_train)
            record = {
                "max_depth": depth,
                "train_f1": float(f1_score(y_train, model.predict(X_train), zero_division=0)),
                "validation_f1": float(f1_score(y_val, model.predict(X_val), zero_division=0)),
            }
            depth_results.append(record)
            print(f"深度 {depth}：训练F1={record['train_f1']:.6f}，验证F1={record['validation_f1']:.6f}")
        save_csv("depth_comparison.csv", depth_results)
    print(f"\n结果保存到：{RESULTS_DIR}")


if __name__ == "__main__":
    main()
