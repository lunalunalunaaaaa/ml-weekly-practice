# 第十一周：逻辑回归、SVM 与 KNN

已实现三个实践：对同一份 Wine 数据比较逻辑回归阈值、线性与 RBF SVM 边界，以及 KNN 的尺度与邻居数。三个实践复用数据划分、训练集标准化和绘图范围。

## 安装与运行

在仓库根目录执行：

```bash
python -m pip install -r week11/requirements.txt
python -m week11.run_practice1
python -m week11.run_practice2
python -m week11.run_practice3
```

仓库已有依赖的虚拟环境可以直接运行：

```bash
.venv/bin/python -m week11.run_practice1
.venv/bin/python -m week11.run_practice2
.venv/bin/python -m week11.run_practice3
```

也支持 `python week11/run_practice1.py`，或进入 `week11` 后运行 `python run_practice1.py`。结果根据脚本位置写入 `week11/results/`，重复运行会覆盖本实践结果；使用 Agg 后端保存图片，不弹出窗口。数据由 scikit-learn 内置提供，无需下载。

## 代码阅读顺序

1. `data.py` 的 `prepare_data()`：保留 `class_1`、`class_2`，分别映射为 0、1；只取 `alcohol`、`proline`。两次按类别分层切分，随机种子均为 42，比例约 60%/20%/20%。原始行号始终保留。
2. `StandardScaler().fit(X_raw[train])`：只用训练集计算均值和标准差，其他样本沿用同一套统计量。
3. `run_practice1.py` 的 `model.fit(...)`：学习两个特征的权重和偏置。训练只发生一次。
4. `decision_function(...)`：计算第 107 行的分数 `z = w1*x1 + w2*x2 + b`。`X[[row]]` 保留 `(1, 2)` 的样本表形状。
5. `p_manual = ...` 与 `predict_proba(...)`：手算 sigmoid，并与模型返回的正类概率核对。先检查 `classes_`，再定位标签 1 对应的概率列。
6. `y_pred = (p_val >= threshold).astype(int)`：分别用两个阈值给类别；不重新训练、不改变概率。`confusion_matrix(..., labels=[0, 1]).ravel()` 依次返回 TN、FP、FN、TP，F1 以类别 1 为正类。
7. `plot_boundaries()`：对公共网格预测正类概率，画出概率 0.3、0.5 的两条等值线。叠加验证样本，以真实类别着色，圈出第 107 行。

第 107 行指原始数据从 0 开始的行号，属于验证集，真实标签为 0。切分后不能把它当作验证集内的位置。测试集保留供后续方案确定后的最终评价，本实践不计算测试指标，也不使用测试样本确定绘图范围。

## 输出文件

- `results/practice1_metrics.csv`：两个阈值的 TN、FP、FN、TP、正类 F1 与第 107 行预测。
- `results/practice1_validation_predictions.csv`：每个验证样本的原始行号、标签、正类概率以及两个阈值的预测。
- `results/practice1_observations.json`：实际依赖版本、数据划分、标准化统计量、模型参数、第 107 行的分数和概率。
- `results/practice1_boundaries.png`：同一张二维图上的两条平行概率等值线、验证样本和第 107 行。横纵轴均为标准化后的特征，图片采用英文标签以避免中文字体依赖。

## 如何解释结果

改变阈值只改变“把概率转换为类别”的最后一步。阈值从 0.5 降到 0.3，正类概率位于 `[0.3, 0.5)` 的样本会由预测 0 改为预测 1。误报 FP 只可能增加或不变，漏报 FN 只可能减少或不变，F1 不保证提高。

概率 0.5 对应分数 0，概率 0.3 对应分数 `log(0.3 / 0.7) ≈ -0.847`。两条边界分别满足 `w1*x1 + w2*x2 + b = 0` 和 `w1*x1 + w2*x2 + b = -0.847`。权重不变，所以两条直线平行。

依赖版本沿用本仓库可用环境（scikit-learn 1.7.2）；任务文档的参考版本是 1.5.1。提交与讲解时以实际运行输出为准。

## 本次运行结果

训练 71 条、验证 24 条、测试 24 条。第 107 行的决策分数为 `-0.751853`，手算 sigmoid 和 `predict_proba` 的正类概率均约为 `0.320418`。

| 阈值 | TN | FP（误报） | FN（漏报） | TP | 正类 F1 | 第 107 行预测 |
|---|---:|---:|---:|---:|---:|---:|
| 0.5 | 11 | 3 | 0 | 10 | 0.869565 | 0 |
| 0.3 | 8 | 6 | 0 | 10 | 0.769231 | 1 |

降低阈值后多出了 3 次误报，漏报保持为 0，因此本次正类 F1 下降。第 107 行本来属于类别 0，降低阈值后成为新增误报之一。

![逻辑回归两个阈值的概率等值线与验证样本](results/practice1_boundaries.png)

## 实践二：线性 SVM 与 RBF SVM

在仓库根目录单独运行，不要求先运行实践一：

```bash
.venv/bin/python -m week11.run_practice2
```

也支持 `python week11/run_practice2.py`，或进入 `week11` 后运行 `python run_practice2.py`。输出写入相同的 `results/` 文件夹，只覆盖 `practice2_` 开头的结果。

### 建议阅读顺序

1. `run_practice2.py` 的 `main()` 调用 `prepare_data()`，与实践一复用同样的划分和训练集标准化。
2. `linear = SVC(kernel="linear", C=1.0)` 创建线性模型，随后 `linear.fit(...)` 训练。
3. `rbf = SVC(kernel="rbf", C=1.0, gamma=0.5)` 创建 RBF 模型，使用相同训练数据重新 `fit`。C 保持不变。
4. `decision_function(...)` 获取分数，`predict(...)` 给出类别。类别顺序为 `[0, 1]`，正分对应类别 1，负分对应类别 0；分数不是概率。
5. `f1_score(...)` 比较整个验证集的正类 F1，混淆矩阵顺序仍为 TN、FP、FN、TP。测试集不参与评价。
6. `model.support_vectors_` 给出支持向量；`model.support_` 是训练数组内部的位置，用 `data.train[model.support_]` 找回原始行号。
7. `plot_boundary()` 对公共网格计算决策分数：线性 SVM 画 `-1、0、1` 三条等值线，RBF SVM 画 `0` 等值线。`0` 为分类边界；线性模型的两条虚线是间隔线。

线性图额外重现实践一的逻辑回归 `p=0.5` 边界，以灰色点线显示。两张图使用相同坐标范围：小圆点为训练样本，三角形为验证样本，蓝色/橙色表示真实类别 0/1，空心黑圈表示支持向量，黄色星形标出第 107 行。浅蓝/浅橙背景表示预测类别 0/1，点的真实颜色不会随预测改变。

### 输出文件与实测结果

- `results/practice2_linear_boundary.png`：线性 SVM 的边界、两条间隔线、支持向量和逻辑回归对照线。
- `results/practice2_rbf_boundary.png`：RBF SVM 的弯曲边界与支持向量。
- `results/practice2_metrics.csv`：两个模型的参数、混淆矩阵、正类 F1、支持向量数量、第 107 行分数与预测。
- `results/practice2_validation_predictions.csv`：每个验证样本的原始行号、真实标签和两个模型的分数、预测。
- `results/practice2_support_vectors.csv`：支持向量的原始行号、真实标签、标准化坐标、决策分数及带符号的对偶系数。
- `results/practice2_observations.json`：依赖版本、数据划分、标准化统计量、支持向量行号、第 107 行结果，以及线性模型的权重、偏置和间隔宽度。

| 模型 | 第 107 行分数 | 第 107 行预测 | 验证正类 F1 | 支持向量数量 |
|---|---:|---:|---:|---:|
| 线性 SVM | -0.536421 | 0 | 0.833333 | 36 |
| RBF SVM | 0.048227 | 1 | 0.833333 | 42 |

两者都是 TN=10、FP=4、FN=0、TP=10，但具体错误样本不同：第 107 行从正确预测 0 变成误报，第 74 行从误报变成正确预测 0。整体 F1 相同，不代表逐条预测相同。

![线性 SVM 的决策边界、间隔与支持向量](results/practice2_linear_boundary.png)

![RBF SVM 的决策边界与支持向量](results/practice2_rbf_boundary.png)

## 实践三：KNN 的尺度与邻居数

在仓库根目录单独运行，不要求先运行前两项实践：

```bash
.venv/bin/python -m week11.run_practice3
```

也支持 `python week11/run_practice3.py`，或进入 `week11` 后运行 `python run_practice3.py`。结果保存到 `results/`，只覆盖 `practice3_` 开头的文件。

### 建议阅读顺序

1. `run_practice3.py` 的 `main()` 复用 `prepare_data()`，配置原始特征 k=7、标准化特征 k=7、标准化特征 k=1 三组实验。
2. `KNeighborsClassifier(n_neighbors=k, weights="uniform", metric="euclidean")` 指定邻居数、等权投票和欧氏距离；`fit(features[data.train], data.y[data.train])` 提供训练样本和标签。
3. `kneighbors(features[[row]])` 查询第 107 行，返回从近到远的距离和训练数组内部位置。`data.train[positions[0]]` 映射回原始行号，`data.y[neighbor_rows]` 获取邻居的真实标签。
4. `np.bincount(neighbor_labels, minlength=2)` 分别统计类别 0、1 的票数，`predict(...)` 获取预测。原始模型查询原始特征，标准化模型查询标准化特征，不能混用。
5. 三种配置都预测同一组验证样本，计算混淆矩阵与正类 F1。邻居只来自训练集，测试集不参与评价。
6. `plot_boundary()` 只使用标准化、k=7 的模型，在公共网格上调用 `predict()`，按预测类别涂色。黑线是两种预测区域的分界，不是概率或 SVM 分数等值线。

### 输出文件

- `results/practice3_metrics.csv`：三种配置的参数、混淆矩阵、正类 F1、第 107 行票数和预测。
- `results/practice3_neighbors.csv`：第 107 行在三种配置下的邻居，按距离从近到远排列；包含排名、原始行号、距离、真实类别、原始特征以及实际用于计算距离的特征。两组 k=7 加一组 k=1，共 15 行。
- `results/practice3_validation_predictions.csv`：24 个验证样本的原始行号、真实标签和三种配置的预测类别。
- `results/practice3_observations.json`：依赖版本、划分、训练集标准化统计量、第 107 行特征，以及各配置的邻居行号、标签、距离、票数和预测。
- `results/practice3_knn_boundary.png`：标准化、k=7 的分类区域。小圆点为训练样本，三角形为验证样本，蓝色/橙色为真实类别 0/1；浅蓝/浅橙背景为预测类别 0/1。星形表示第 107 行，黑圈表示它的七个训练邻居。

`distance` 的尺度由 `feature_space` 指明。原始距离与标准化距离采用不同的尺子，不能直接比较数值大小来评价好坏。图上黑圈是邻居，不是实践二的支持向量。

### 本次结果

| 配置 | 第 107 行邻居标签（由近到远） | 类别 0/1 票数 | 第 107 行预测 | 验证正类 F1 |
|---|---|---|---:|---:|
| 原始特征，k=7 | 0, 0, 1, 0, 1, 0, 0 | 5 / 2 | 0 | 0.600000 |
| 标准化，k=7 | 0, 1, 1, 1, 0, 0, 1 | 3 / 4 | 1 | 0.869565 |
| 标准化，k=1 | 0 | 1 / 0 | 0 | 0.782609 |

原始特征 k=7 的邻居原始行号为 `92, 116, 151, 90, 156, 77, 66`；标准化 k=7 为 `92, 151, 171, 131, 67, 59, 132`。两种尺度下最近邻都是第 92 行，但后面的邻居变化导致七票的结果不同。

三种配置的 TN/FP/FN/TP 依次为 `10/4/4/6`、`11/3/0/10`、`10/4/1/9`。本次标准化 k=7 的验证 F1 最高，但第 107 行恰好是一次误报，不能只凭一个样本选择配置。测试集继续保留，不根据测试结果调整参数。

![标准化 k=7 的 KNN 分类区域和第 107 行的七个邻居](results/practice3_knn_boundary.png)
